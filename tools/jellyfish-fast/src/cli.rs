//! Full Jellyfish 2.3.0 CLI option parser + FastBio runtime flags.

use crate::simd::SimdMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub struct CountOpts {
    pub k: usize,
    pub size_hint: u64,
    pub threads: usize,
    pub canonical: bool,
    pub output: String,
    pub lower_count: Option<u64>,
    pub upper_count: Option<u64>,
    pub min_qual_char: Option<u8>,
    pub quality_start: i32,
    pub min_quality: Option<i32>,
    pub if_file: Option<String>,
    pub text: bool,
    pub timing_file: Option<String>,
    pub inputs: Vec<String>,
    pub device: DeviceMode,
    pub simd: SimdMode,
}

#[derive(Clone, Debug)]
pub struct DumpOpts {
    pub column: bool,
    pub tab: bool,
    pub lower_count: Option<u64>,
    pub upper_count: Option<u64>,
    pub output: Option<String>,
    pub db: String,
}

#[derive(Clone, Debug)]
pub struct HistoOpts {
    pub low: u64,
    pub high: u64,
    pub increment: u64,
    pub threads: usize,
    pub full: bool,
    pub output: Option<String>,
    pub db: String,
}

#[derive(Clone, Debug)]
pub struct StatsOpts {
    pub lower_count: u64,
    pub upper_count: u64,
    pub output: Option<String>,
    pub db: String,
}

#[derive(Clone, Debug)]
pub struct QueryOpts {
    pub sequence_files: Vec<String>,
    pub output: Option<String>,
    pub interactive: bool,
    pub db: String,
    pub mers: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeMode {
    Sum,
    Min,
    Max,
}

#[derive(Clone, Debug)]
pub struct MergeOpts {
    pub output: String,
    pub mode: MergeMode,
    pub jaccard: bool,
    pub lower_count: Option<u64>,
    pub upper_count: Option<u64>,
    pub inputs: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct InfoOpts {
    pub json: bool,
    pub cmd: bool,
    pub db: String,
}

#[derive(Clone, Debug)]
pub enum Command {
    Count(CountOpts),
    Dump(DumpOpts),
    Histo(HistoOpts),
    Stats(StatsOpts),
    Query(QueryOpts),
    Merge(MergeOpts),
    Info(InfoOpts),
    Help(String),
    Version,
}

pub fn parse_size_suffix(s: &str) -> Result<u64, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty size value".into());
    }
    let (num_str, mult) = match s.as_bytes().last().unwrap() {
        b'k' | b'K' => (&s[..s.len() - 1], 1_000u64),
        b'm' | b'M' => (&s[..s.len() - 1], 1_000_000u64),
        b'g' | b'G' => (&s[..s.len() - 1], 1_000_000_000u64),
        b't' | b'T' => (&s[..s.len() - 1], 1_000_000_000_000u64),
        _ => (s, 1u64),
    };
    let v: u64 = num_str
        .parse()
        .map_err(|_| format!("invalid size '{s}'"))?;
    v.checked_mul(mult)
        .ok_or_else(|| format!("size overflow '{s}'"))
}

fn parse_device(s: &str) -> Result<DeviceMode, String> {
    match s {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        _ => Err(format!("invalid --device '{s}' (expected cpu|gpu|auto)")),
    }
}

fn parse_simd(s: &str) -> Result<SimdMode, String> {
    match s {
        "auto" => Ok(SimdMode::Auto),
        "scalar" => Ok(SimdMode::Scalar),
        "avx2" => Ok(SimdMode::Avx2),
        "avx512" => Ok(SimdMode::Avx512),
        _ => Err(format!(
            "invalid --simd '{s}' (expected auto|avx512|avx2|scalar)"
        )),
    }
}

/// Extract option value from `--opt=val`, `-oval`, or next argument.
fn take_val(args: &[String], idx: &mut usize, inline: Option<&str>, name: &str) -> Result<String, String> {
    if let Some(v) = inline {
        return Ok(v.to_string());
    }
    *idx += 1;
    if *idx >= args.len() {
        return Err(format!("option '{name}' requires a value"));
    }
    Ok(args[*idx].clone())
}

pub fn top_help() -> String {
    "\
Usage: jellyfish-fast <cmd> [options] arg...
Where <cmd> is one of: count, dump, histo, stats, query, merge, info.
Options:
  --version        Display version
  --help           Display this message
"
    .to_string()
}

pub fn parse_args(argv: &[String]) -> Result<Command, String> {
    if argv.len() < 2 {
        return Err("missing subcommand (use --help for usage)".into());
    }
    match argv[1].as_str() {
        "-h" | "--help" => return Ok(Command::Help(top_help())),
        "-V" | "--version" => return Ok(Command::Version),
        "count" => parse_count(&argv[2..]),
        "dump" => parse_dump(&argv[2..]),
        "histo" => parse_histo(&argv[2..]),
        "stats" => parse_stats(&argv[2..]),
        "query" => parse_query(&argv[2..]),
        "merge" => parse_merge(&argv[2..]),
        "info" => parse_info(&argv[2..]),
        other => Err(format!("unknown subcommand '{other}' (use --help for usage)")),
    }
}

fn count_help() -> String {
    "\
Usage: jellyfish-fast count [options] file:path+

Count k-mers in FASTA or FASTQ files (supports .gz and /dev/stdin).

Options:
  -m, --mer-len=uint32         *Length of mer (1..31)
  -s, --size=uint64             Initial hash size hint (accepts K/M/G suffix; auto-grows)
  -t, --threads=uint32          Number of threads (1)
  -C, --canonical               Count canonical min(kmer, revcomp(kmer)) (false)
  -o, --output=string           Output file (mer_counts.jf)
  -L, --lower-count=uint64      Don't output k-mer with count < lower-count
  -U, --upper-count=uint64      Don't output k-mer with count > upper-count
  -Q, --min-qual-char=char      Bases with quality < char are treated as N
      --quality-start=int32     ASCII base for quality scores (64)
      --min-quality=int32       Minimum quality score
      --if=path                 Count only k-mers present in this file
      --text                    Output sorted text format instead of binary
  -c, --counter-len=uint32      Accepted for CLI compatibility
  -F, --Files=uint32            Accepted for CLI compatibility
      --device=cpu|gpu|auto     Compute backend (default: cpu)
      --gpu=0|1                 Enable/disable GPU backend (default: 0)
      --simd=auto|avx512|avx2|scalar  CPU SIMD ISA override (default: auto)
  -h, --help                    This message
  -V, --version                 Version
"
    .to_string()
}

fn parse_count(args: &[String]) -> Result<Command, String> {
    let mut k: Option<usize> = None;
    let mut size_hint: u64 = 0;
    let mut threads: usize = 1;
    let mut canonical = false;
    let mut output = "mer_counts.jf".to_string();
    let mut lower_count: Option<u64> = None;
    let mut upper_count: Option<u64> = None;
    let mut min_qual_char: Option<u8> = None;
    let mut quality_start: i32 = 64;
    let mut min_quality: Option<i32> = None;
    let mut if_file: Option<String> = None;
    let mut text = false;
    let mut timing_file: Option<String> = None;
    let mut inputs: Vec<String> = Vec::new();
    let mut device = DeviceMode::Cpu;
    let mut simd = SimdMode::Auto;

    let mut i = 0usize;
    let mut positional_only = false;
    while i < args.len() {
        let a = &args[i];
        if positional_only || a == "-" || !a.starts_with('-') {
            inputs.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            positional_only = true;
            i += 1;
            continue;
        }
        if a.starts_with("--") {
            let (flag, inline) = match a.find('=') {
                Some(p) => (&a[..p], Some(&a[p + 1..])),
                None => (a.as_str(), None),
            };
            match flag {
                "--help" | "--full-help" | "--usage" => return Ok(Command::Help(count_help())),
                "--version" => return Ok(Command::Version),
                "--mer-len" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    k = Some(v.parse().map_err(|_| format!("invalid --mer-len '{v}'"))?);
                }
                "--size" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    size_hint = parse_size_suffix(&v)?;
                }
                "--threads" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    threads = v.parse().map_err(|_| format!("invalid --threads '{v}'"))?;
                }
                "--canonical" => canonical = true,
                "--output" => output = take_val(args, &mut i, inline, flag)?,
                "--lower-count" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    lower_count = Some(v.parse().map_err(|_| format!("invalid --lower-count '{v}'"))?);
                }
                "--upper-count" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    upper_count = Some(v.parse().map_err(|_| format!("invalid --upper-count '{v}'"))?);
                }
                "--min-qual-char" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    let b = v.as_bytes().first().copied().ok_or("empty --min-qual-char")?;
                    min_qual_char = Some(b);
                }
                "--quality-start" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    quality_start = v.parse().map_err(|_| format!("invalid --quality-start '{v}'"))?;
                }
                "--min-quality" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    min_quality = Some(v.parse().map_err(|_| format!("invalid --min-quality '{v}'"))?);
                }
                "--if" => if_file = Some(take_val(args, &mut i, inline, flag)?),
                "--text" => text = true,
                "--timing" => timing_file = Some(take_val(args, &mut i, inline, flag)?),
                "--counter-len" | "--out-counter-len" | "--Files" | "--reprobes"
                | "--bf-size" | "--bf-fp" => {
                    let _ = take_val(args, &mut i, inline, flag)?;
                }
                "--disk" => {}
                "--device" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    device = parse_device(&v)?;
                }
                "--gpu" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    device = match v.as_str() {
                        "1" | "true" | "yes" => DeviceMode::Gpu,
                        "0" | "false" | "no" => DeviceMode::Cpu,
                        _ => return Err(format!("invalid --gpu '{v}' (expected 0 or 1)")),
                    };
                }
                "--simd" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    simd = parse_simd(&v)?;
                }
                _ => return Err(format!("unknown option '{flag}' for count")),
            }
            i += 1;
        } else {
            // Short flags (may be clustered like -Ct16 or attached like -m21)
            let bytes = a.as_bytes();
            let mut j = 1usize;
            while j < bytes.len() {
                let ch = bytes[j] as char;
                let rest = if j + 1 < bytes.len() {
                    Some(&a[j + 1..])
                } else {
                    None
                };
                match ch {
                    'h' => return Ok(Command::Help(count_help())),
                    'V' => return Ok(Command::Version),
                    'C' => {
                        canonical = true;
                        j += 1;
                    }
                    'm' => {
                        let v = take_val(args, &mut i, rest, "-m")?;
                        k = Some(v.parse().map_err(|_| format!("invalid -m '{v}'"))?);
                        break;
                    }
                    's' => {
                        let v = take_val(args, &mut i, rest, "-s")?;
                        size_hint = parse_size_suffix(&v)?;
                        break;
                    }
                    't' => {
                        let v = take_val(args, &mut i, rest, "-t")?;
                        threads = v.parse().map_err(|_| format!("invalid -t '{v}'"))?;
                        break;
                    }
                    'o' => {
                        output = take_val(args, &mut i, rest, "-o")?;
                        break;
                    }
                    'L' => {
                        let v = take_val(args, &mut i, rest, "-L")?;
                        lower_count = Some(v.parse().map_err(|_| format!("invalid -L '{v}'"))?);
                        break;
                    }
                    'U' => {
                        let v = take_val(args, &mut i, rest, "-U")?;
                        upper_count = Some(v.parse().map_err(|_| format!("invalid -U '{v}'"))?);
                        break;
                    }
                    'Q' => {
                        let v = take_val(args, &mut i, rest, "-Q")?;
                        let b = v.as_bytes().first().copied().ok_or("empty -Q")?;
                        min_qual_char = Some(b);
                        break;
                    }
                    'c' | 'F' | 'p' => {
                        let _ = take_val(args, &mut i, rest, &format!("-{ch}"))?;
                        break;
                    }
                    _ => return Err(format!("unknown option '-{ch}' for count")),
                }
            }
            i += 1;
        }
    }

    let k = k.ok_or("count requires -m / --mer-len <1..31>")?;
    if k == 0 || k > 31 {
        return Err(format!("mer length -m must be in 1..=31 (got {k})"));
    }
    if threads == 0 {
        return Err("threads -t must be >= 1".into());
    }
    if inputs.is_empty() {
        return Err("count requires at least one input FASTA/FASTQ file (or '-' / '/dev/stdin')".into());
    }

    Ok(Command::Count(CountOpts {
        k,
        size_hint,
        threads,
        canonical,
        output,
        lower_count,
        upper_count,
        min_qual_char,
        quality_start,
        min_quality,
        if_file,
        text,
        timing_file,
        inputs,
        device,
        simd,
    }))
}

fn dump_help() -> String {
    "\
Usage: jellyfish-fast dump [options] db:path

Options:
  -c, --column             Column format: 'kmer count' (default: FASTA >count\\nkmer)
  -t, --tab                Tab separator in column format
  -L, --lower-count=uint64 Don't output k-mer with count < lower-count
  -U, --upper-count=uint64 Don't output k-mer with count > upper-count
  -o, --output=string      Output file (default: stdout)
  -h, --help               This message
  -V, --version            Version
"
    .to_string()
}

fn parse_dump(args: &[String]) -> Result<Command, String> {
    let mut column = false;
    let mut tab = false;
    let mut lower_count = None;
    let mut upper_count = None;
    let mut output = None;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if !a.starts_with('-') || a == "-" {
            pos.push(a.clone());
            i += 1;
            continue;
        }
        if a.starts_with("--") {
            let (flag, inline) = match a.find('=') {
                Some(p) => (&a[..p], Some(&a[p + 1..])),
                None => (a.as_str(), None),
            };
            match flag {
                "--help" | "--usage" => return Ok(Command::Help(dump_help())),
                "--version" => return Ok(Command::Version),
                "--column" => column = true,
                "--tab" => tab = true,
                "--lower-count" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    lower_count = Some(v.parse().map_err(|_| format!("invalid --lower-count '{v}'"))?);
                }
                "--upper-count" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    upper_count = Some(v.parse().map_err(|_| format!("invalid --upper-count '{v}'"))?);
                }
                "--output" => output = Some(take_val(args, &mut i, inline, flag)?),
                _ => return Err(format!("unknown option '{flag}' for dump")),
            }
            i += 1;
        } else {
            let bytes = a.as_bytes();
            let mut j = 1usize;
            while j < bytes.len() {
                let ch = bytes[j] as char;
                let rest = if j + 1 < bytes.len() { Some(&a[j + 1..]) } else { None };
                match ch {
                    'h' => return Ok(Command::Help(dump_help())),
                    'V' => return Ok(Command::Version),
                    'c' => { column = true; j += 1; }
                    't' => { tab = true; j += 1; }
                    'L' => {
                        let v = take_val(args, &mut i, rest, "-L")?;
                        lower_count = Some(v.parse().map_err(|_| format!("invalid -L '{v}'"))?);
                        break;
                    }
                    'U' => {
                        let v = take_val(args, &mut i, rest, "-U")?;
                        upper_count = Some(v.parse().map_err(|_| format!("invalid -U '{v}'"))?);
                        break;
                    }
                    'o' => {
                        output = Some(take_val(args, &mut i, rest, "-o")?);
                        break;
                    }
                    _ => return Err(format!("unknown option '-{ch}' for dump")),
                }
            }
            i += 1;
        }
    }
    if pos.len() != 1 {
        return Err("dump requires exactly 1 database file".into());
    }
    Ok(Command::Dump(DumpOpts {
        column,
        tab,
        lower_count,
        upper_count,
        output,
        db: pos.remove(0),
    }))
}

fn histo_help() -> String {
    "\
Usage: jellyfish-fast histo [options] db:path

Options:
  -l, --low=uint64         Low count value of histogram (1)
  -h, --high=uint64        High count value of histogram (10000)
  -i, --increment=uint64   Increment value for buckets (1)
  -t, --threads=uint32     Number of threads (1)
  -f, --full               Full histo. Don't skip count 0 (false)
  -o, --output=string      Output file (default: stdout)
      --help               This message
  -V, --version            Version
"
    .to_string()
}

fn parse_histo(args: &[String]) -> Result<Command, String> {
    let mut low = 1u64;
    let mut high = 10000u64;
    let mut increment = 1u64;
    let mut threads = 1usize;
    let mut full = false;
    let mut output = None;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if !a.starts_with('-') || a == "-" {
            pos.push(a.clone());
            i += 1;
            continue;
        }
        if a.starts_with("--") {
            let (flag, inline) = match a.find('=') {
                Some(p) => (&a[..p], Some(&a[p + 1..])),
                None => (a.as_str(), None),
            };
            match flag {
                "--help" | "--full-help" | "--usage" => return Ok(Command::Help(histo_help())),
                "--version" => return Ok(Command::Version),
                "--low" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    low = v.parse().map_err(|_| format!("invalid --low '{v}'"))?;
                }
                "--high" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    high = v.parse().map_err(|_| format!("invalid --high '{v}'"))?;
                }
                "--increment" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    increment = v.parse().map_err(|_| format!("invalid --increment '{v}'"))?;
                }
                "--threads" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    threads = v.parse().map_err(|_| format!("invalid --threads '{v}'"))?;
                }
                "--full" => full = true,
                "--output" => output = Some(take_val(args, &mut i, inline, flag)?),
                "--verbose" => {}
                _ => return Err(format!("unknown option '{flag}' for histo")),
            }
            i += 1;
        } else {
            let bytes = a.as_bytes();
            let mut j = 1usize;
            while j < bytes.len() {
                let ch = bytes[j] as char;
                let rest = if j + 1 < bytes.len() { Some(&a[j + 1..]) } else { None };
                match ch {
                    'U' => return Ok(Command::Help(histo_help())),
                    'V' => return Ok(Command::Version),
                    'f' => { full = true; j += 1; }
                    'v' => { j += 1; }
                    'l' => {
                        let v = take_val(args, &mut i, rest, "-l")?;
                        low = v.parse().map_err(|_| format!("invalid -l '{v}'"))?;
                        break;
                    }
                    'h' => {
                        let v = take_val(args, &mut i, rest, "-h")?;
                        high = v.parse().map_err(|_| format!("invalid -h '{v}'"))?;
                        break;
                    }
                    'i' => {
                        let v = take_val(args, &mut i, rest, "-i")?;
                        increment = v.parse().map_err(|_| format!("invalid -i '{v}'"))?;
                        break;
                    }
                    't' => {
                        let v = take_val(args, &mut i, rest, "-t")?;
                        threads = v.parse().map_err(|_| format!("invalid -t '{v}'"))?;
                        break;
                    }
                    'o' => {
                        output = Some(take_val(args, &mut i, rest, "-o")?);
                        break;
                    }
                    _ => return Err(format!("unknown option '-{ch}' for histo")),
                }
            }
            i += 1;
        }
    }
    if increment == 0 {
        return Err("histo --increment must be >= 1".into());
    }
    if threads == 0 {
        return Err("histo --threads must be >= 1".into());
    }
    if pos.len() != 1 {
        return Err("histo requires exactly 1 database file".into());
    }
    Ok(Command::Histo(HistoOpts {
        low,
        high,
        increment,
        threads,
        full,
        output,
        db: pos.remove(0),
    }))
}

fn stats_help() -> String {
    "\
Usage: jellyfish-fast stats [options] db:path

Options:
  -L, --lower-count=uint64 Don't consider k-mer with count < lower-count (0)
  -U, --upper-count=uint64 Don't consider k-mer with count > upper-count (2^64-1)
  -o, --output=string      Output file (default: stdout)
  -h, --help               This message
  -V, --version            Version
"
    .to_string()
}

fn parse_stats(args: &[String]) -> Result<Command, String> {
    let mut lower_count = 0u64;
    let mut upper_count = u64::MAX;
    let mut output = None;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if !a.starts_with('-') || a == "-" {
            pos.push(a.clone());
            i += 1;
            continue;
        }
        if a.starts_with("--") {
            let (flag, inline) = match a.find('=') {
                Some(p) => (&a[..p], Some(&a[p + 1..])),
                None => (a.as_str(), None),
            };
            match flag {
                "--help" | "--full-help" | "--usage" => return Ok(Command::Help(stats_help())),
                "--version" => return Ok(Command::Version),
                "--lower-count" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    lower_count = v.parse().map_err(|_| format!("invalid --lower-count '{v}'"))?;
                }
                "--upper-count" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    upper_count = v.parse().map_err(|_| format!("invalid --upper-count '{v}'"))?;
                }
                "--output" => output = Some(take_val(args, &mut i, inline, flag)?),
                "--verbose" => {}
                _ => return Err(format!("unknown option '{flag}' for stats")),
            }
            i += 1;
        } else {
            let bytes = a.as_bytes();
            let mut j = 1usize;
            while j < bytes.len() {
                let ch = bytes[j] as char;
                let rest = if j + 1 < bytes.len() { Some(&a[j + 1..]) } else { None };
                match ch {
                    'h' => return Ok(Command::Help(stats_help())),
                    'V' => return Ok(Command::Version),
                    'v' => { j += 1; }
                    'L' => {
                        let v = take_val(args, &mut i, rest, "-L")?;
                        lower_count = v.parse().map_err(|_| format!("invalid -L '{v}'"))?;
                        break;
                    }
                    'U' => {
                        let v = take_val(args, &mut i, rest, "-U")?;
                        upper_count = v.parse().map_err(|_| format!("invalid -U '{v}'"))?;
                        break;
                    }
                    'o' => {
                        output = Some(take_val(args, &mut i, rest, "-o")?);
                        break;
                    }
                    _ => return Err(format!("unknown option '-{ch}' for stats")),
                }
            }
            i += 1;
        }
    }
    if pos.len() != 1 {
        return Err("stats requires exactly 1 database file".into());
    }
    Ok(Command::Stats(StatsOpts {
        lower_count,
        upper_count,
        output,
        db: pos.remove(0),
    }))
}

fn query_help() -> String {
    "\
Usage: jellyfish-fast query [options] db:path [mers:string...]

Options:
  -s, --sequence=path      Output counts for all k-mers in FASTA/FASTQ file
  -o, --output=path        Output file (default: stdout)
  -i, --interactive        Read k-mers from stdin, print counts only
  -l, --load               Accepted for CLI compatibility
  -L, --no-load            Accepted for CLI compatibility
  -h, --help               This message
  -V, --version            Version
"
    .to_string()
}

fn parse_query(args: &[String]) -> Result<Command, String> {
    let mut sequence_files = Vec::new();
    let mut output = None;
    let mut interactive = false;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if !a.starts_with('-') || a == "-" {
            pos.push(a.clone());
            i += 1;
            continue;
        }
        if a.starts_with("--") {
            let (flag, inline) = match a.find('=') {
                Some(p) => (&a[..p], Some(&a[p + 1..])),
                None => (a.as_str(), None),
            };
            match flag {
                "--help" | "--usage" => return Ok(Command::Help(query_help())),
                "--version" => return Ok(Command::Version),
                "--sequence" => sequence_files.push(take_val(args, &mut i, inline, flag)?),
                "--output" => output = Some(take_val(args, &mut i, inline, flag)?),
                "--interactive" => interactive = true,
                "--load" | "--no-load" => {}
                _ => return Err(format!("unknown option '{flag}' for query")),
            }
            i += 1;
        } else {
            let bytes = a.as_bytes();
            let mut j = 1usize;
            while j < bytes.len() {
                let ch = bytes[j] as char;
                let rest = if j + 1 < bytes.len() { Some(&a[j + 1..]) } else { None };
                match ch {
                    'h' | 'U' => return Ok(Command::Help(query_help())),
                    'V' => return Ok(Command::Version),
                    'i' => { interactive = true; j += 1; }
                    'l' | 'L' => { j += 1; }
                    's' => {
                        sequence_files.push(take_val(args, &mut i, rest, "-s")?);
                        break;
                    }
                    'o' => {
                        output = Some(take_val(args, &mut i, rest, "-o")?);
                        break;
                    }
                    _ => return Err(format!("unknown option '-{ch}' for query")),
                }
            }
            i += 1;
        }
    }
    if pos.is_empty() {
        return Err("query requires a database file".into());
    }
    let db = pos.remove(0);
    Ok(Command::Query(QueryOpts {
        sequence_files,
        output,
        interactive,
        db,
        mers: pos,
    }))
}

fn merge_help() -> String {
    "\
Usage: jellyfish-fast merge [options] input1.jf input2.jf [...]

Options:
  -o, --output=string      Output file (mer_counts_merged.jf)
  -m, --min                Compute min count instead of sum
  -M, --max                Compute max count instead of sum
  -j, --jaccard            Compute jaccard and weighted jaccard similarities
  -L, --lower-count=uint64 Don't output k-mer with count < lower-count
  -U, --upper-count=uint64 Don't output k-mer with count > upper-count
  -h, --help               This message
  -V, --version            Version
"
    .to_string()
}

fn parse_merge(args: &[String]) -> Result<Command, String> {
    let mut output = "mer_counts_merged.jf".to_string();
    let mut mode = MergeMode::Sum;
    let mut jaccard = false;
    let mut lower_count = None;
    let mut upper_count = None;
    let mut inputs = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if !a.starts_with('-') || a == "-" {
            inputs.push(a.clone());
            i += 1;
            continue;
        }
        if a.starts_with("--") {
            let (flag, inline) = match a.find('=') {
                Some(p) => (&a[..p], Some(&a[p + 1..])),
                None => (a.as_str(), None),
            };
            match flag {
                "--help" | "--usage" => return Ok(Command::Help(merge_help())),
                "--version" => return Ok(Command::Version),
                "--output" => output = take_val(args, &mut i, inline, flag)?,
                "--min" => mode = MergeMode::Min,
                "--max" => mode = MergeMode::Max,
                "--jaccard" => jaccard = true,
                "--lower-count" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    lower_count = Some(v.parse().map_err(|_| format!("invalid --lower-count '{v}'"))?);
                }
                "--upper-count" => {
                    let v = take_val(args, &mut i, inline, flag)?;
                    upper_count = Some(v.parse().map_err(|_| format!("invalid --upper-count '{v}'"))?);
                }
                _ => return Err(format!("unknown option '{flag}' for merge")),
            }
            i += 1;
        } else {
            let bytes = a.as_bytes();
            let mut j = 1usize;
            while j < bytes.len() {
                let ch = bytes[j] as char;
                let rest = if j + 1 < bytes.len() { Some(&a[j + 1..]) } else { None };
                match ch {
                    'h' => return Ok(Command::Help(merge_help())),
                    'V' => return Ok(Command::Version),
                    'm' => { mode = MergeMode::Min; j += 1; }
                    'M' => { mode = MergeMode::Max; j += 1; }
                    'j' => { jaccard = true; j += 1; }
                    'o' => {
                        output = take_val(args, &mut i, rest, "-o")?;
                        break;
                    }
                    'L' => {
                        let v = take_val(args, &mut i, rest, "-L")?;
                        lower_count = Some(v.parse().map_err(|_| format!("invalid -L '{v}'"))?);
                        break;
                    }
                    'U' => {
                        let v = take_val(args, &mut i, rest, "-U")?;
                        upper_count = Some(v.parse().map_err(|_| format!("invalid -U '{v}'"))?);
                        break;
                    }
                    _ => return Err(format!("unknown option '-{ch}' for merge")),
                }
            }
            i += 1;
        }
    }
    if inputs.len() < 2 {
        return Err("merge requires at least 2 database files".into());
    }
    Ok(Command::Merge(MergeOpts {
        output,
        mode,
        jaccard,
        lower_count,
        upper_count,
        inputs,
    }))
}

fn info_help() -> String {
    "\
Usage: jellyfish-fast info [options] db:path

Options:
  -j, --json               Dump header metadata as JSON
  -c, --cmd                Display summary command representation
  -s, --skip               Accepted for CLI compatibility
  -h, --help               This message
  -V, --version            Version
"
    .to_string()
}

fn parse_info(args: &[String]) -> Result<Command, String> {
    let mut json = false;
    let mut cmd = false;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if !a.starts_with('-') || a == "-" {
            pos.push(a.clone());
            i += 1;
            continue;
        }
        if a.starts_with("--") {
            match a.as_str() {
                "--help" | "--usage" => return Ok(Command::Help(info_help())),
                "--version" => return Ok(Command::Version),
                "--json" => json = true,
                "--cmd" => cmd = true,
                "--skip" => {}
                _ => return Err(format!("unknown option '{a}' for info")),
            }
            i += 1;
        } else {
            let bytes = a.as_bytes();
            let mut j = 1usize;
            while j < bytes.len() {
                let ch = bytes[j] as char;
                match ch {
                    'h' | 'U' => return Ok(Command::Help(info_help())),
                    'V' => return Ok(Command::Version),
                    'j' => { json = true; j += 1; }
                    'c' => { cmd = true; j += 1; }
                    's' => { j += 1; }
                    _ => return Err(format!("unknown option '-{ch}' for info")),
                }
            }
            i += 1;
        }
    }
    if pos.len() != 1 {
        return Err("info requires exactly 1 database file".into());
    }
    Ok(Command::Info(InfoOpts {
        json,
        cmd,
        db: pos.remove(0),
    }))
}
