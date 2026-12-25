use crate::adapter::{Adapter, AdapterSpecKind, RawAdapterSpec};
use crate::simd;
use std::env;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Trim,
    Retain,
    Mask,
    Lowercase,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairFilter {
    Any,
    Both,
    First,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportType {
    Full,
    Minimal,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Config {
    pub raw_args: Vec<String>,
    pub cores: usize,
    pub error_rate: f64,
    pub indels: bool,
    pub times: usize,
    pub min_overlap: usize,
    pub match_read_wildcards: bool,
    pub match_adapter_wildcards: bool,
    pub action: Action,
    pub revcomp: bool,

    pub adapters_r1: Vec<Adapter>,
    pub adapters_r2: Vec<Adapter>,
    pub pair_adapters: bool,

    pub cut_r1: Vec<i32>,
    pub cut_r2: Vec<i32>,
    pub qual_cutoff_5p: Option<i32>,
    pub qual_cutoff_3p: Option<i32>,
    pub nextseq_trim: Option<i32>,
    pub quality_base: i32,
    pub shorten_length: Option<i32>,
    pub trim_n: bool,
    pub poly_a: bool,
    pub zero_cap: bool,
    pub length_tag: Option<String>,
    pub strip_suffixes: Vec<String>,
    pub prefix: Option<String>,
    pub suffix: Option<String>,

    pub min_length: (Option<usize>, Option<usize>),
    pub max_length: (Option<usize>, Option<usize>),
    pub max_n: Option<f64>,
    pub max_expected_errors: Option<f64>,
    pub discard_trimmed: bool,
    pub discard_untrimmed: bool,
    pub discard_casava: bool,
    pub pair_filter: PairFilter,

    pub quiet: bool,
    pub report_type: ReportType,
    pub output: Option<String>,
    pub paired_output: Option<String>,
    pub fasta_output: bool,
    pub compression_level: u32,
    pub info_file: Option<String>,
    pub too_short_output: Option<String>,
    pub too_short_paired_output: Option<String>,
    pub too_long_output: Option<String>,
    pub too_long_paired_output: Option<String>,
    pub untrimmed_output: Option<String>,
    pub untrimmed_paired_output: Option<String>,

    pub interleaved: bool,
    pub input1: String,
    pub input2: Option<String>,
    pub is_paired: bool,
}

pub enum CliExit {
    Help,
    Version,
    Info,
}

pub fn print_version() {
    println!("cutadapt-fast 0.2.0 (Cutadapt 3.1 compatible)");
}

pub fn print_info() {
    println!(
        "cutadapt-fast 0.2.0 (Cutadapt 3.1 drop-in; SIMD: {})",
        simd::simd_name()
    );
}

pub fn print_help() {
    print!(
        "cutadapt version 3.1 (cutadapt-fast 0.2.0, SIMD: {})\n\
\n\
Clean-room Rust + C11 SIMD drop-in replacement for Cutadapt 3.1\n\
(Original Cutadapt by Marcel Martin, EMBnet.journal 17(1):10-12, 2011, MIT License).\n\
\n\
Usage:\n\
    cutadapt -a ADAPTER [options] [-o output.fastq] input.fastq\n\
    cutadapt -a ADAPT1 -A ADAPT2 [options] -o out1.fastq -p out2.fastq in1.fastq in2.fastq\n\
\n\
Options:\n\
  -h, --help                 Show this help message and exit\n\
  --version                  Show version number and exit\n\
  --info                     Show build and SIMD acceleration details\n\
  -j CORES, --cores CORES    Number of CPU cores (0 = auto-detect; default: 1)\n\
  --device DEVICE            Compute device (cpu only; default: cpu)\n\
  --simd MODE                SIMD backend: auto, avx512, avx2, scalar (default: auto)\n\
\n\
Finding adapters:\n\
  -a ADAPTER, --adapter      3' adapter (R1)\n\
  -g ADAPTER, --front        5' adapter (R1)\n\
  -b ADAPTER, --anywhere     5' or 3' adapter (R1)\n\
  -A / -G / -B ADAPTER       3' / 5' / anywhere adapter (R2)\n\
  -e E, --error-rate E       Max error rate [0,1) or max errors >= 1 (default: 0.1)\n\
  --no-indels                Allow only mismatches in alignments\n\
  -n COUNT, --times COUNT    Remove up to COUNT adapters per read (default: 1)\n\
  -O LEN, --overlap LEN      Minimum overlap length (default: 3)\n\
  --match-read-wildcards     Interpret IUPAC wildcards in reads\n\
  -N, --no-match-adapter-wildcards  Ignore IUPAC wildcards in adapters\n\
  --action {{trim,retain,mask,lowercase,none}}\n\
  --rc, --revcomp            Check read and its reverse complement\n\
\n\
Read modifications:\n\
  -u LEN, --cut LEN          Unconditional cut on R1 (+5', -3')\n\
  -U LEN                     Unconditional cut on R2 (+5', -3')\n\
  -q [5',]3', --quality-cutoff  Quality trimming before adapter removal\n\
  --nextseq-trim CUTOFF      NextSeq 2-color dark-G quality trimming\n\
  --quality-base N           ASCII quality base (default: 33)\n\
  -l LEN, --length LEN       Shorten reads to LEN after adapter trimming\n\
  --trim-n                   Trim flanking N bases\n\
  --poly-a                   Trim 3' poly-A tails\n\
  -z, --zero-cap             Cap negative quality values to 0\n\
\n\
Filtering:\n\
  -m LEN[:LEN2], --minimum-length  Discard reads shorter than LEN\n\
  -M LEN[:LEN2], --maximum-length  Discard reads longer than LEN\n\
  --max-n COUNT              Discard reads with > COUNT (or fraction) N bases\n\
  --max-ee, --max-expected-errors  Discard reads exceeding expected errors\n\
  --discard-trimmed          Discard reads containing an adapter\n\
  --discard-untrimmed        Discard reads without an adapter\n\
  --discard-casava           Discard reads failing CASAVA filter (:Y:)\n\
  --pair-filter {{any,both,first}}  Paired-end filter mode (default: any)\n\
\n\
Output:\n\
  -o FILE, --output FILE     Output file (R1; default stdout)\n\
  -p FILE, --paired-output   Paired output file (R2)\n\
  -Z                         Fast gzip level 1 compression\n\
  --interleaved              Interleaved paired-end input/output\n\
  --quiet                    Print only errors\n\
  --report {{full,minimal}}    Report format (default: full)\n",
        simd::simd_name()
    );
}

fn parse_len_pair(s: &str) -> Result<(Option<usize>, Option<usize>), String> {
    if let Some((a, b)) = s.split_once(':') {
        let p1 = if a.is_empty() {
            None
        } else {
            Some(a.parse::<usize>().map_err(|_| format!("invalid length: {}", s))?)
        };
        let p2 = if b.is_empty() {
            None
        } else {
            Some(b.parse::<usize>().map_err(|_| format!("invalid length: {}", s))?)
        };
        Ok((p1, p2))
    } else {
        let v = s
            .parse::<usize>()
            .map_err(|_| format!("invalid length: {}", s))?;
        Ok((Some(v), Some(v)))
    }
}

pub fn parse_args() -> Result<Result<Config, CliExit>, String> {
    let args: Vec<String> = env::args().collect();
    let raw_args = args[1..].to_vec();

    if raw_args.is_empty() {
        return Ok(Err(CliExit::Help));
    }

    let mut cores: usize = 1;
    let mut error_rate: f64 = 0.1;
    let mut indels = true;
    let mut times: usize = 1;
    let mut min_overlap: usize = 3;
    let mut match_read_wildcards = false;
    let mut match_adapter_wildcards = true;
    let mut action = Action::Trim;
    let mut revcomp = false;

    let mut specs_r1: Vec<RawAdapterSpec> = Vec::new();
    let mut specs_r2: Vec<RawAdapterSpec> = Vec::new();
    let mut pair_adapters = false;

    let mut cut_r1: Vec<i32> = Vec::new();
    let mut cut_r2: Vec<i32> = Vec::new();
    let mut qual_cutoff_5p: Option<i32> = None;
    let mut qual_cutoff_3p: Option<i32> = None;
    let mut nextseq_trim: Option<i32> = None;
    let mut quality_base: i32 = 33;
    let mut shorten_length: Option<i32> = None;
    let mut trim_n = false;
    let mut poly_a = false;
    let mut zero_cap = false;
    let mut length_tag: Option<String> = None;
    let mut strip_suffixes: Vec<String> = Vec::new();
    let mut prefix: Option<String> = None;
    let mut suffix: Option<String> = None;

    let mut min_length: (Option<usize>, Option<usize>) = (None, None);
    let mut max_length: (Option<usize>, Option<usize>) = (None, None);
    let mut max_n: Option<f64> = None;
    let mut max_expected_errors: Option<f64> = None;
    let mut discard_trimmed = false;
    let mut discard_untrimmed = false;
    let mut discard_casava = false;
    let mut pair_filter = PairFilter::Any;

    let mut quiet = false;
    let mut report_type = ReportType::Full;
    let mut output: Option<String> = None;
    let mut paired_output: Option<String> = None;
    let mut fasta_output = false;
    let mut compression_level: u32 = 6;
    let mut info_file: Option<String> = None;
    let mut too_short_output: Option<String> = None;
    let mut too_short_paired_output: Option<String> = None;
    let mut too_long_output: Option<String> = None;
    let mut too_long_paired_output: Option<String> = None;
    let mut untrimmed_output: Option<String> = None;
    let mut untrimmed_paired_output: Option<String> = None;
    let mut interleaved = false;

    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0;
    while i < raw_args.len() {
        let arg = &raw_args[i];
        if arg == "--" {
            positionals.extend(raw_args[i + 1..].iter().cloned());
            break;
        }
        if arg == "-" || !arg.starts_with('-') {
            positionals.push(arg.clone());
            i += 1;
            continue;
        }

        // Split --opt=val if present
        let (opt, inline_val): (&str, Option<String>) = if arg.starts_with("--") {
            if let Some((k, v)) = arg.split_once('=') {
                (k, Some(v.to_string()))
            } else {
                (arg.as_str(), None)
            }
        } else if arg.len() > 2 && matches!(
            arg.as_bytes()[1],
            b'a' | b'g' | b'b' | b'A' | b'G' | b'B' | b'e' | b'n' | b'O' | b'u' | b'U'
                | b'q' | b'l' | b'm' | b'M' | b'o' | b'p' | b'j' | b'x' | b'y'
        ) {
            (&arg[..2], Some(arg[2..].to_string()))
        } else {
            (arg.as_str(), None)
        };

        let next_val = |idx: &mut usize, inline: Option<String>, name: &str| -> Result<String, String> {
            if let Some(v) = inline {
                Ok(v)
            } else {
                *idx += 1;
                if *idx >= raw_args.len() {
                    Err(format!("option {} requires an argument", name))
                } else {
                    Ok(raw_args[*idx].clone())
                }
            }
        };

        match opt {
            "-h" | "--help" => return Ok(Err(CliExit::Help)),
            "--version" => return Ok(Err(CliExit::Version)),
            "--info" => return Ok(Err(CliExit::Info)),
            "--debug" => {}
            "--device" => {
                let v = next_val(&mut i, inline_val, opt)?;
                if v != "cpu" {
                    return Err(format!("unsupported --device '{}' (only 'cpu' is supported)", v));
                }
            }
            "--simd" => {
                let v = next_val(&mut i, inline_val, opt)?;
                simd::set_simd_mode(&v)?;
            }
            "-j" | "--cores" => {
                let v = next_val(&mut i, inline_val, opt)?;
                let n: usize = v.parse().map_err(|_| format!("invalid --cores: {}", v))?;
                cores = if n == 0 {
                    std::thread::available_parallelism()
                        .map(|p| p.get())
                        .unwrap_or(1)
                } else {
                    n
                };
            }
            "-a" | "--adapter" => {
                let v = next_val(&mut i, inline_val, opt)?;
                specs_r1.push(RawAdapterSpec { kind: AdapterSpecKind::Back, spec: v });
            }
            "-g" | "--front" => {
                let v = next_val(&mut i, inline_val, opt)?;
                specs_r1.push(RawAdapterSpec { kind: AdapterSpecKind::Front, spec: v });
            }
            "-b" | "--anywhere" => {
                let v = next_val(&mut i, inline_val, opt)?;
                specs_r1.push(RawAdapterSpec { kind: AdapterSpecKind::Anywhere, spec: v });
            }
            "-A" => {
                let v = next_val(&mut i, inline_val, opt)?;
                specs_r2.push(RawAdapterSpec { kind: AdapterSpecKind::Back, spec: v });
            }
            "-G" => {
                let v = next_val(&mut i, inline_val, opt)?;
                specs_r2.push(RawAdapterSpec { kind: AdapterSpecKind::Front, spec: v });
            }
            "-B" => {
                let v = next_val(&mut i, inline_val, opt)?;
                specs_r2.push(RawAdapterSpec { kind: AdapterSpecKind::Anywhere, spec: v });
            }
            "-e" | "--error-rate" | "--errors" => {
                let v = next_val(&mut i, inline_val, opt)?;
                error_rate = v.parse().map_err(|_| format!("invalid -e: {}", v))?;
                if error_rate < 0.0 {
                    return Err("error rate must be >= 0".into());
                }
            }
            "--no-indels" => indels = false,
            "-n" | "--times" => {
                let v = next_val(&mut i, inline_val, opt)?;
                times = v.parse().map_err(|_| format!("invalid -n: {}", v))?;
            }
            "-O" | "--overlap" => {
                let v = next_val(&mut i, inline_val, opt)?;
                min_overlap = v.parse().map_err(|_| format!("invalid -O: {}", v))?;
            }
            "--match-read-wildcards" => match_read_wildcards = true,
            "-N" | "--no-match-adapter-wildcards" => match_adapter_wildcards = false,
            "--action" => {
                let v = next_val(&mut i, inline_val, opt)?;
                action = match v.as_str() {
                    "trim" => Action::Trim,
                    "retain" => Action::Retain,
                    "mask" => Action::Mask,
                    "lowercase" => Action::Lowercase,
                    "none" => Action::None,
                    _ => return Err(format!("invalid --action: {}", v)),
                };
            }
            "--rc" | "--revcomp" => revcomp = true,
            "--pair-adapters" => pair_adapters = true,
            "-u" | "--cut" => {
                let v = next_val(&mut i, inline_val, opt)?;
                let c: i32 = v.parse().map_err(|_| format!("invalid -u: {}", v))?;
                cut_r1.push(c);
            }
            "-U" => {
                let v = next_val(&mut i, inline_val, opt)?;
                let c: i32 = v.parse().map_err(|_| format!("invalid -U: {}", v))?;
                cut_r2.push(c);
            }
            "-q" | "--quality-cutoff" => {
                let v = next_val(&mut i, inline_val, opt)?;
                if let Some((a, b)) = v.split_once(',') {
                    let q5: i32 = a.parse().map_err(|_| format!("invalid -q: {}", v))?;
                    let q3: i32 = b.parse().map_err(|_| format!("invalid -q: {}", v))?;
                    qual_cutoff_5p = Some(q5);
                    qual_cutoff_3p = Some(q3);
                } else {
                    let q3: i32 = v.parse().map_err(|_| format!("invalid -q: {}", v))?;
                    qual_cutoff_3p = Some(q3);
                }
            }
            "--nextseq-trim" => {
                let v = next_val(&mut i, inline_val, opt)?;
                nextseq_trim = Some(v.parse().map_err(|_| format!("invalid --nextseq-trim: {}", v))?);
            }
            "--quality-base" => {
                let v = next_val(&mut i, inline_val, opt)?;
                quality_base = v.parse().map_err(|_| format!("invalid --quality-base: {}", v))?;
            }
            "-l" | "--length" => {
                let v = next_val(&mut i, inline_val, opt)?;
                shorten_length = Some(v.parse().map_err(|_| format!("invalid -l: {}", v))?);
            }
            "--trim-n" => trim_n = true,
            "--poly-a" => poly_a = true,
            "-z" | "--zero-cap" => zero_cap = true,
            "--length-tag" => length_tag = Some(next_val(&mut i, inline_val, opt)?),
            "--strip-suffix" => strip_suffixes.push(next_val(&mut i, inline_val, opt)?),
            "-x" | "--prefix" => prefix = Some(next_val(&mut i, inline_val, opt)?),
            "-y" | "--suffix" => suffix = Some(next_val(&mut i, inline_val, opt)?),
            "-m" | "--minimum-length" => {
                let v = next_val(&mut i, inline_val, opt)?;
                min_length = parse_len_pair(&v)?;
            }
            "-M" | "--maximum-length" => {
                let v = next_val(&mut i, inline_val, opt)?;
                max_length = parse_len_pair(&v)?;
            }
            "--max-n" => {
                let v = next_val(&mut i, inline_val, opt)?;
                max_n = Some(v.parse().map_err(|_| format!("invalid --max-n: {}", v))?);
            }
            "--max-ee" | "--max-expected-errors" => {
                let v = next_val(&mut i, inline_val, opt)?;
                max_expected_errors = Some(v.parse().map_err(|_| format!("invalid --max-ee: {}", v))?);
            }
            "--discard-trimmed" | "--discard" => discard_trimmed = true,
            "--discard-untrimmed" | "--trimmed-only" => discard_untrimmed = true,
            "--discard-casava" => discard_casava = true,
            "--pair-filter" => {
                let v = next_val(&mut i, inline_val, opt)?;
                pair_filter = match v.as_str() {
                    "any" => PairFilter::Any,
                    "both" => PairFilter::Both,
                    "first" => PairFilter::First,
                    _ => return Err(format!("invalid --pair-filter: {}", v)),
                };
            }
            "--quiet" => quiet = true,
            "--report" => {
                let v = next_val(&mut i, inline_val, opt)?;
                report_type = match v.as_str() {
                    "full" => ReportType::Full,
                    "minimal" => ReportType::Minimal,
                    _ => return Err(format!("invalid --report: {}", v)),
                };
            }
            "-o" | "--output" => output = Some(next_val(&mut i, inline_val, opt)?),
            "-p" | "--paired-output" => paired_output = Some(next_val(&mut i, inline_val, opt)?),
            "--fasta" => fasta_output = true,
            "-Z" => compression_level = 1,
            "--info-file" => info_file = Some(next_val(&mut i, inline_val, opt)?),
            "--too-short-output" => too_short_output = Some(next_val(&mut i, inline_val, opt)?),
            "--too-short-paired-output" => {
                too_short_paired_output = Some(next_val(&mut i, inline_val, opt)?);
            }
            "--too-long-output" => too_long_output = Some(next_val(&mut i, inline_val, opt)?),
            "--too-long-paired-output" => {
                too_long_paired_output = Some(next_val(&mut i, inline_val, opt)?);
            }
            "--untrimmed-output" => untrimmed_output = Some(next_val(&mut i, inline_val, opt)?),
            "--untrimmed-paired-output" => {
                untrimmed_paired_output = Some(next_val(&mut i, inline_val, opt)?);
            }
            "--interleaved" => interleaved = true,
            other => return Err(format!("unrecognized argument: {}", other)),
        }
        i += 1;
    }

    if positionals.is_empty() {
        return Err("missing input file".into());
    }
    if positionals.len() > 2 {
        return Err("at most two input files are supported".into());
    }

    let input1 = positionals[0].clone();
    let input2 = positionals.get(1).cloned();
    let is_paired = input2.is_some() || interleaved;

    if is_paired && !interleaved && paired_output.is_none() && output.is_some() {
        return Err("paired-end mode requires -p/--paired-output when -o is used".into());
    }

    let adapters_r1 = Adapter::build_list(
        &specs_r1,
        error_rate,
        min_overlap,
        indels,
        match_read_wildcards,
        match_adapter_wildcards,
    )?;
    let adapters_r2 = Adapter::build_list(
        &specs_r2,
        error_rate,
        min_overlap,
        indels,
        match_read_wildcards,
        match_adapter_wildcards,
    )?;

    Ok(Ok(Config {
        raw_args,
        cores,
        error_rate,
        indels,
        times,
        min_overlap,
        match_read_wildcards,
        match_adapter_wildcards,
        action,
        revcomp,
        adapters_r1,
        adapters_r2,
        pair_adapters,
        cut_r1,
        cut_r2,
        qual_cutoff_5p,
        qual_cutoff_3p,
        nextseq_trim,
        quality_base,
        shorten_length,
        trim_n,
        poly_a,
        zero_cap,
        length_tag,
        strip_suffixes,
        prefix,
        suffix,
        min_length,
        max_length,
        max_n,
        max_expected_errors,
        discard_trimmed,
        discard_untrimmed,
        discard_casava,
        pair_filter,
        quiet,
        report_type,
        output,
        paired_output,
        fasta_output,
        compression_level,
        info_file,
        too_short_output,
        too_short_paired_output,
        too_long_output,
        too_long_paired_output,
        untrimmed_output,
        untrimmed_paired_output,
        interleaved,
        input1,
        input2,
        is_paired,
    }))
}
