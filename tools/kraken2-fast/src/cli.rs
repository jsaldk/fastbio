//! Command line: the `kraken2` wrapper syntax (Perl Getopt::Long semantics:
//! `-` or `--`, unique-prefix abbreviations, `--opt=value`, case-insensitive,
//! options and files intermixed) plus the native `classify` short options when
//! invoked under that name.

use crate::util::{die_code, die_tool, EX_USAGE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Cli {
    pub db: Option<String>,
    pub hash_file: Option<String>,
    pub taxo_file: Option<String>,
    pub opts_file: Option<String>,
    pub threads: usize,
    pub quick: bool,
    pub unclassified_out: Option<String>,
    pub classified_out: Option<String>,
    pub output: Option<String>,
    pub confidence: f64,
    pub memory_mapping: bool,
    pub paired: bool,
    pub single_file_pairs: bool,
    pub use_names: bool,
    pub gzip: bool,
    pub bzip2: bool,
    pub min_base_quality: i32,
    pub report: Option<String>,
    pub mpa_style: bool,
    pub report_zero_counts: bool,
    pub min_hit_groups: i64,
    pub device: Device,
    pub gpu_index: Option<i32>,
    pub info: bool,
    pub files: Vec<String>,
    /// invoked as the native `classify` binary
    pub classify_mode: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Flag,
    Int,
    Float,
    Str,
}

const LONG: &[(&str, Kind)] = &[
    ("help", Kind::Flag),
    ("version", Kind::Flag),
    ("db", Kind::Str),
    ("threads", Kind::Int),
    ("quick", Kind::Flag),
    ("unclassified-out", Kind::Str),
    ("classified-out", Kind::Str),
    ("output", Kind::Str),
    ("confidence", Kind::Float),
    ("memory-mapping", Kind::Flag),
    ("paired", Kind::Flag),
    ("use-names", Kind::Flag),
    ("gzip-compressed", Kind::Flag),
    ("bzip2-compressed", Kind::Flag),
    ("only-classified-output", Kind::Flag),
    ("minimum-base-quality", Kind::Int),
    ("report", Kind::Str),
    ("use-mpa-style", Kind::Flag),
    ("report-zero-counts", Kind::Flag),
    ("minimum-hit-groups", Kind::Int),
    // kraken2-fast extensions
    ("device", Kind::Str),
    ("gpu", Kind::Int),
    ("info", Kind::Flag),
];

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn usage(code: i32) -> ! {
    let prog = crate::util::prog_name();
    let def_threads = std::env::var("KRAKEN2_NUM_THREADS").ok().and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(1);
    let default_db = std::env::var("KRAKEN2_DEFAULT_DB").map(|d| format!("\"{}\"", d)).unwrap_or_else(|_| "none".into());
    eprint!(
        "Usage: {prog} [options] <filename(s)>

Options:
  --db NAME               Name for Kraken 2 DB
                          (default: {default_db})
  --threads NUM           Number of threads (default: {def_threads})
  --quick                 Quick operation (use first hit or hits)
  --unclassified-out FILENAME
                          Print unclassified sequences to filename
  --classified-out FILENAME
                          Print classified sequences to filename
  --output FILENAME       Print output to filename (default: stdout); \"-\" will
                          suppress normal output
  --confidence FLOAT      Confidence score threshold (default: 0.0); must be
                          in [0, 1].
  --minimum-base-quality NUM
                          Minimum base quality used in classification (def: 0,
                          only effective with FASTQ input).
  --report FILENAME       Print a report with aggregrate counts/clade to file
  --use-mpa-style         With --report, format report output like Kraken 1's
                          kraken-mpa-report
  --report-zero-counts    With --report, report counts for ALL taxa, even if
                          counts are zero
  --memory-mapping        Avoids loading database into RAM
  --paired                The filenames provided have paired-end reads
  --use-names             Print scientific names instead of just taxids
  --gzip-compressed       Input files are compressed with gzip
  --bzip2-compressed      Input files are compressed with bzip2
  --minimum-hit-groups NUM
                          Minimum number of hit groups (overlapping k-mers
                          sharing the same minimizer) needed to make a call
                          (default: 2)
  --help                  Print this message
  --version               Print version information

kraken2-fast options:
  --device auto|cuda|cpu  Where to run the k-mer search (default: auto = CUDA
                          when a GPU and a fitting VRAM budget exist, else CPU)
  --gpu NUM               CUDA device index (default: most free memory)
  --info                  Print database, CPU SIMD and GPU information and exit

If none of the *-compressed flags are specified, and the filename provided
is a regular file, automatic format detection is attempted.
"
    );
    std::process::exit(code)
}

pub fn print_version() -> ! {
    println!("Kraken version 2.0.9-beta");
    println!("Copyright 2013-2020, Derrick Wood (dwood@cs.jhu.edu)");
    println!("kraken2-fast {} (native Rust + C SIMD + CUDA reimplementation of the classifier)", VERSION);
    std::process::exit(0)
}

fn default_cli() -> Cli {
    Cli {
        db: None,
        hash_file: None,
        taxo_file: None,
        opts_file: None,
        threads: 1,
        quick: false,
        unclassified_out: None,
        classified_out: None,
        output: None,
        confidence: 0.0,
        memory_mapping: false,
        paired: false,
        single_file_pairs: false,
        use_names: false,
        gzip: false,
        bzip2: false,
        min_base_quality: 0,
        report: None,
        mpa_style: false,
        report_zero_counts: false,
        min_hit_groups: 2,
        device: Device::Auto,
        gpu_index: None,
        info: false,
        files: Vec::new(),
        classify_mode: false,
    }
}

/// Getopt::Long "=i": an invalid value is reported and the option ignored
/// (upstream does not check GetOptions' result, so the run continues).
fn parse_int(name: &str, v: &str) -> Option<i64> {
    let t = v.trim_start_matches('+');
    match t.parse::<i64>() {
        Ok(x) if !v.is_empty() && v.bytes().skip(usize::from(v.starts_with(['+', '-']))).all(|c| c.is_ascii_digit()) => Some(x),
        _ => {
            eprintln!("Value \"{}\" invalid for option {} (number expected)", v, name);
            None
        }
    }
}

/// Getopt::Long "=f", with the same invalid-value behaviour as `parse_int`.
fn parse_float(name: &str, v: &str) -> Option<f64> {
    let ok = {
        let b = v.as_bytes();
        let mut i = usize::from(v.starts_with(['+', '-']));
        let digits_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let mut nd = i - digits_start;
        if i < b.len() && b[i] == b'.' {
            i += 1;
            let s = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            nd += i - s;
        }
        if nd > 0 && i < b.len() && (b[i] == b'e' || b[i] == b'E') {
            i += 1;
            if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                i += 1;
            }
            let s = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i == s {
                i = usize::MAX;
            }
        }
        nd > 0 && i == b.len()
    };
    match v.parse::<f64>() {
        Ok(x) if ok => Some(x),
        _ => {
            eprintln!("Value \"{}\" invalid for option {} (real number expected)", v, name);
            None
        }
    }
}

fn resolve_long(name: &str) -> Result<(&'static str, Kind), String> {
    let lname = name.to_ascii_lowercase();
    if let Some(&(n, k)) = LONG.iter().find(|(n, _)| *n == lname) {
        return Ok((n, k));
    }
    let hits: Vec<_> = LONG.iter().filter(|(n, _)| n.starts_with(&lname)).collect();
    match hits.len() {
        1 => Ok((hits[0].0, hits[0].1)),
        0 => Err(format!("Unknown option: {}", name)),
        _ => Err(format!(
            "Option {} is ambiguous ({})",
            name,
            hits.iter().map(|h| h.0).collect::<Vec<_>>().join(", ")
        )),
    }
}

pub fn parse(args: Vec<String>) -> Cli {
    let argv0 = args.first().cloned().unwrap_or_default();
    if argv0.rsplit('/').next() == Some("classify") {
        return parse_classify(args);
    }
    let mut c = default_cli();
    let mut threads: Option<i64> = None;
    let mut i = 1;
    let mut only_files = false;
    while i < args.len() {
        let a = &args[i];
        i += 1;
        if only_files || a == "-" || !a.starts_with('-') {
            c.files.push(a.clone());
            continue;
        }
        if a == "--" {
            only_files = true;
            continue;
        }
        let body = a.trim_start_matches('-');
        let (name, inline) = match body.split_once('=') {
            Some((n, v)) => (n, Some(v.to_string())),
            None => (body, None),
        };
        let (name, kind) = match resolve_long(name) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("{}", e);
                continue;
            }
        };
        let val = if kind == Kind::Flag {
            None
        } else {
            match inline {
                Some(v) => Some(v),
                None if i < args.len() => {
                    i += 1;
                    Some(args[i - 1].clone())
                }
                None => {
                    eprintln!("Option {} requires an argument", name);
                    continue;
                }
            }
        };
        let v = val.as_deref().unwrap_or("");
        match name {
            "help" => usage(0),
            "version" => print_version(),
            "db" => c.db = Some(v.into()),
            "threads" => threads = parse_int(name, v).or(threads),
            "quick" => c.quick = true,
            "unclassified-out" => c.unclassified_out = Some(v.into()),
            "classified-out" => c.classified_out = Some(v.into()),
            "output" => c.output = Some(v.into()),
            "confidence" => c.confidence = parse_float(name, v).unwrap_or(c.confidence),
            "memory-mapping" => c.memory_mapping = true,
            "paired" => c.paired = true,
            "use-names" => c.use_names = true,
            "gzip-compressed" => c.gzip = true,
            "bzip2-compressed" => c.bzip2 = true,
            "only-classified-output" => {}
            "minimum-base-quality" => c.min_base_quality = parse_int(name, v).map_or(c.min_base_quality, |x| x as i32),
            "report" => c.report = Some(v.into()),
            "use-mpa-style" => c.mpa_style = true,
            "report-zero-counts" => c.report_zero_counts = true,
            "minimum-hit-groups" => c.min_hit_groups = parse_int(name, v).unwrap_or(c.min_hit_groups),
            "device" => {
                c.device = match v.to_ascii_lowercase().as_str() {
                    "auto" => Device::Auto,
                    "cuda" | "gpu" => Device::Cuda,
                    "cpu" => Device::Cpu,
                    _ => die_tool(EX_USAGE, &format!("--device must be auto, cuda or cpu (got \"{}\")", v)),
                }
            }
            "gpu" => c.gpu_index = parse_int(name, v).map(|x| x as i32).or(c.gpu_index),
            "info" => c.info = true,
            _ => unreachable!(),
        }
    }
    let t = threads.unwrap_or_else(|| {
        std::env::var("KRAKEN2_NUM_THREADS").ok().and_then(|v| v.trim().parse::<i64>().ok()).filter(|&t| t != 0).unwrap_or(1)
    });
    if t < 1 {
        die_code(EX_USAGE, "number of threads can't be less than 1");
    }
    c.threads = t as usize;
    c
}

/// Native `classify` syntax: getopt "h?H:t:o:T:p:R:C:U:O:Q:g:nmzqPSM".
fn parse_classify(args: Vec<String>) -> Cli {
    let mut c = default_cli();
    c.classify_mode = true;
    c.min_hit_groups = 0;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].clone();
        if a == "--" {
            i += 1;
            break;
        }
        if !a.starts_with('-') || a == "-" {
            break;
        }
        let b = a.as_bytes();
        let mut j = 1;
        i += 1;
        while j < b.len() {
            let o = b[j] as char;
            j += 1;
            let needs = "HtoTpRCUOQg".contains(o);
            let val = if needs {
                if j < b.len() {
                    let v = a[j..].to_string();
                    j = b.len();
                    v
                } else if i < args.len() {
                    i += 1;
                    args[i - 1].clone()
                } else {
                    eprintln!("classify: option requires an argument -- '{}'", o);
                    classify_usage(EX_USAGE)
                }
            } else {
                String::new()
            };
            match o {
                'h' | '?' => classify_usage(0),
                'H' => c.hash_file = Some(val),
                't' => c.taxo_file = Some(val),
                'o' => c.opts_file = Some(val),
                'T' => {
                    c.confidence = val.trim().parse().unwrap_or_else(|_| die_code(70, "stod"));
                    if !(0.0..=1.0).contains(&c.confidence) {
                        die_code(EX_USAGE, "confidence threshold must be in [0, 1]");
                    }
                }
                'q' => c.quick = true,
                'p' => {
                    let t: i64 = val.trim().parse().unwrap_or(0);
                    if t < 1 {
                        die_code(EX_USAGE, "number of threads can't be less than 1");
                    }
                    c.threads = t as usize;
                }
                'g' => c.min_hit_groups = val.trim().parse().unwrap_or(0),
                'P' => c.paired = true,
                'S' => {
                    c.paired = true;
                    c.single_file_pairs = true;
                }
                'm' => c.mpa_style = true,
                'R' => c.report = Some(val),
                'z' => c.report_zero_counts = true,
                'C' => c.classified_out = Some(val),
                'U' => c.unclassified_out = Some(val),
                'O' => c.output = Some(val),
                'n' => c.use_names = true,
                'Q' => c.min_base_quality = val.trim().parse().unwrap_or(0),
                'M' => c.memory_mapping = true,
                _ => {
                    eprintln!("classify: invalid option -- '{}'", o);
                    classify_usage(0)
                }
            }
        }
    }
    c.files = args[i..].to_vec();
    if c.hash_file.is_none() || c.taxo_file.is_none() || c.opts_file.is_none() {
        eprintln!("classify: mandatory filename missing");
        classify_usage(EX_USAGE);
    }
    if c.mpa_style && c.report.is_none() {
        eprintln!("classify: -m requires -R be used");
        classify_usage(EX_USAGE);
    }
    if let Ok(d) = std::env::var("KRAKEN2_FAST_DEVICE") {
        c.device = match d.as_str() {
            "cpu" => Device::Cpu,
            "cuda" => Device::Cuda,
            _ => Device::Auto,
        };
    }
    c
}

fn classify_usage(code: i32) -> ! {
    eprint!(
        "Usage: classify [options] <fasta/fastq file(s)>

Options: (*mandatory)
* -H filename      Kraken 2 index filename
* -t filename      Kraken 2 taxonomy filename
* -o filename      Kraken 2 options filename
  -q               Quick mode
  -M               Use memory mapping to access hash & taxonomy
  -T NUM           Confidence score threshold (def. 0)
  -p NUM           Number of threads (def. 1)
  -Q NUM           Minimum quality score (FASTQ only, def. 0)
  -P               Process pairs of reads
  -S               Process pairs with mates in same file
  -R filename      Print report to filename
  -m               In comb. w/ -R, use mpa-style report
  -z               In comb. w/ -R, report taxa w/ 0 count
  -n               Print scientific name instead of taxid in Kraken output
  -g NUM           Minimum number of hit groups needed for call
  -C filename      Filename/format to have classified sequences
  -U filename      Filename/format to have unclassified sequences
  -O filename      Output file for normal Kraken output
"
    );
    std::process::exit(code)
}

/// `kraken2lib::find_db`
pub fn find_db(supplied: Option<&str>) -> Result<String, String> {
    let supplied = match supplied {
        Some(s) => s.to_string(),
        None => std::env::var("KRAKEN2_DEFAULT_DB")
            .map_err(|_| "Must specify DB with either --db or $KRAKEN2_DEFAULT_DB".to_string())?,
    };
    let mut db_path = vec![".".to_string()];
    if let Ok(p) = std::env::var("KRAKEN2_DB_PATH") {
        let mut s = p.clone();
        if s.starts_with(':') {
            s = format!(".{}", s);
        }
        if s.ends_with(':') {
            s.push('.');
        }
        if let Some(pos) = s.find("::") {
            s.replace_range(pos..pos + 2, ":.:");
        }
        db_path = s.split(':').map(|x| x.to_string()).collect();
        while db_path.last().map(|x| x.is_empty()).unwrap_or(false) {
            db_path.pop();
        }
    }
    let prefix = if supplied.contains('/') {
        supplied.clone()
    } else {
        let mut found = None;
        for dir in &db_path {
            let cand = format!("{}/{}", dir, supplied);
            if std::path::Path::new(&cand).is_dir() {
                found = Some(cand);
                break;
            }
        }
        match found {
            Some(f) => f,
            None => {
                let printed = std::env::var("KRAKEN2_DB_PATH").map(|p| format!("\"{}\"", p)).unwrap_or_else(|_| "undefined".into());
                return Err(format!("unable to find {} in $KRAKEN2_DB_PATH ({})", supplied, printed));
            }
        }
    };
    for f in ["taxo.k2d", "hash.k2d", "opts.k2d"] {
        if !std::path::Path::new(&format!("{}/{}", prefix, f)).exists() {
            return Err(format!("database (\"{}\") does not contain necessary file {}", prefix, f));
        }
    }
    Ok(prefix)
}
