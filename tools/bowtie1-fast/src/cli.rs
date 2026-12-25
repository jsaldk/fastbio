//! Bowtie 1 (v0.12.7) drop-in CLI parser for `bowtie` and `bowtie-build`.

use crate::simd::SimdMode;
use std::path::Path;

pub const VERSION_STR: &str = "0.12.7 (bowtie1-fast 0.2.0)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFormat {
    Fastq,
    Fasta,
    Raw,
    Cmdline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualEncoding {
    Phred33,
    Phred64,
    Solexa,
    Integer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairOrient {
    Fr,
    Rf,
    Ff,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignPolicy {
    /// `-v <0..=3>`: end-to-end max mismatches, ignore qualities
    EndToEnd(u32),
    /// `-n <0..=3>`: Maq seed mode
    MaqSeed {
        seed_mms: u32,
        seed_len: u32,
        maq_err: u32,
        maq_round: bool,
    },
}

#[derive(Clone, Debug)]
pub struct BuildArgs {
    pub ref_inputs: Vec<String>,
    pub ebwt_base: String,
    pub cmdline_seqs: bool,
    pub off_rate: u32,
    pub ftab_chars: u32,
    pub ntoa: bool,
    pub noref: bool,
    pub justref: bool,
    pub quiet: bool,
    pub threads: usize,
    pub show_help: bool,
    pub show_version: bool,
}

#[derive(Clone, Debug)]
pub struct AlignArgs {
    pub ebwt_base: String,
    pub singles: Vec<String>,
    pub mates1: Vec<String>,
    pub mates2: Vec<String>,
    pub tab12: Vec<String>,
    pub hit_file: Option<String>,

    pub input_format: InputFormat,
    pub qual_encoding: QualEncoding,
    pub skip: u64,
    pub qupto: u64,
    pub trim5: usize,
    pub trim3: usize,

    pub policy: AlignPolicy,
    pub minins: u32,
    pub maxins: u32,
    pub orient: PairOrient,
    pub nofw: bool,
    pub norc: bool,
    pub maxbts: u32,
    pub pairtries: u32,

    pub report_k: u32,
    pub report_all: bool,
    pub max_report_m: Option<u32>,
    pub max_report_cap_m: Option<u32>,
    pub best: bool,
    pub strata: bool,

    pub sam: bool,
    pub sam_nohead: bool,
    pub sam_nosq: bool,
    pub sam_rg: Vec<String>,
    pub mapq: u8,
    pub offbase: u32,
    pub fullref: bool,
    pub refidx: bool,
    pub suppress_cols: Vec<usize>,
    pub quiet: bool,
    pub time_report: bool,
    pub al_file: Option<String>,
    pub un_file: Option<String>,
    pub max_file: Option<String>,

    pub threads: usize,
    pub seed: u64,
    pub device: DeviceMode,
    pub simd: SimdMode,
    pub raw_cmdline: String,

    pub show_help: bool,
    pub show_version: bool,
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum CommandMode {
    Build(BuildArgs),
    Align(AlignArgs),
}

pub fn dispatch_and_parse(args: &[String]) -> Result<CommandMode, String> {
    let prog = args
        .first()
        .map(|s| {
            Path::new(s)
                .file_name()
                .and_then(|x| x.to_str())
                .unwrap_or(s.as_str())
        })
        .unwrap_or("bowtie1-fast");

    let (is_build, start_idx) = if prog.contains("bowtie-build") {
        (true, 1)
    } else if prog == "bowtie" {
        (false, 1)
    } else if let Some(sub) = args.get(1) {
        match sub.as_str() {
            "build" | "bowtie-build" => (true, 2),
            "align" | "bowtie" => (false, 2),
            _ => (false, 1),
        }
    } else {
        (false, 1)
    };

    if is_build {
        parse_build(&args[start_idx..]).map(CommandMode::Build)
    } else {
        let raw_cmdline = args.join(" ");
        parse_align(&args[start_idx..], raw_cmdline).map(CommandMode::Align)
    }
}

fn parse_u32_flag(flag: &str, val: Option<&String>) -> Result<u32, String> {
    let s = val.ok_or_else(|| format!("missing argument for {flag}"))?;
    s.parse::<u32>()
        .map_err(|_| format!("invalid integer for {flag}: {s}"))
}

fn parse_u64_flag(flag: &str, val: Option<&String>) -> Result<u64, String> {
    let s = val.ok_or_else(|| format!("missing argument for {flag}"))?;
    s.parse::<u64>()
        .map_err(|_| format!("invalid integer for {flag}: {s}"))
}

fn parse_usize_flag(flag: &str, val: Option<&String>) -> Result<usize, String> {
    let s = val.ok_or_else(|| format!("missing argument for {flag}"))?;
    s.parse::<usize>()
        .map_err(|_| format!("invalid integer for {flag}: {s}"))
}

fn split_csv(s: &str) -> Vec<String> {
    s.split(',')
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

pub fn parse_build(args: &[String]) -> Result<BuildArgs, String> {
    let mut b = BuildArgs {
        ref_inputs: Vec::new(),
        ebwt_base: String::new(),
        cmdline_seqs: false,
        off_rate: 5,
        ftab_chars: 10,
        ntoa: false,
        noref: false,
        justref: false,
        quiet: false,
        threads: 0, // 0 = auto (up to 4)
        show_help: false,
        show_version: false,
    };
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" | "--usage" => {
                b.show_help = true;
                return Ok(b);
            }
            "--version" => {
                b.show_version = true;
                return Ok(b);
            }
            "-f" => {}
            "-c" => b.cmdline_seqs = true,
            "-C" | "--color" | "-B" => {
                return Err("colorspace (-C/-B) indexes are not supported".into());
            }
            "-a" | "--noauto" | "-p" | "--packed" | "--nodc" => {}
            "--bmax" | "--bmaxdivn" | "--dcv" | "--seed" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("missing argument for {a}"));
                }
            }
            "-r" | "--noref" => b.noref = true,
            "-3" | "--justref" => b.justref = true,
            "-o" | "--offrate" => {
                i += 1;
                b.off_rate = parse_u32_flag(a, args.get(i))?;
                if b.off_rate > 16 {
                    return Err(format!("--offrate out of range (0..=16): {}", b.off_rate));
                }
            }
            "-t" | "--ftabchars" => {
                i += 1;
                b.ftab_chars = parse_u32_flag(a, args.get(i))?;
                if b.ftab_chars == 0 || b.ftab_chars > 13 {
                    return Err(format!(
                        "--ftabchars out of range (1..=13): {}",
                        b.ftab_chars
                    ));
                }
            }
            "--ntoa" => b.ntoa = true,
            "-q" | "--quiet" => b.quiet = true,
            "--threads" => {
                i += 1;
                b.threads = parse_usize_flag(a, args.get(i))?.max(1);
            }
            "--simd" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| "missing argument for --simd".to_string())?;
                match s.as_str() {
                    "auto" => crate::simd::configure_simd(SimdMode::Auto),
                    "avx512" => crate::simd::configure_simd(SimdMode::Avx512),
                    "avx2" => crate::simd::configure_simd(SimdMode::Avx2),
                    "scalar" => crate::simd::configure_simd(SimdMode::Scalar),
                    _ => return Err(format!("invalid --simd mode: {s}")),
                }
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("unknown bowtie-build option: {s}"));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err(
            "Usage: bowtie-build [options]* <reference_in> <ebwt_outfile_base>".to_string(),
        );
    }
    b.ref_inputs = split_csv(&pos[0]);
    if b.ref_inputs.is_empty() {
        return Err("empty <reference_in>".into());
    }
    b.ebwt_base = pos[1].clone();
    Ok(b)
}

pub fn parse_align(args: &[String], raw_cmdline: String) -> Result<AlignArgs, String> {
    let mut cfg = AlignArgs {
        ebwt_base: String::new(),
        singles: Vec::new(),
        mates1: Vec::new(),
        mates2: Vec::new(),
        tab12: Vec::new(),
        hit_file: None,

        input_format: InputFormat::Fastq,
        qual_encoding: QualEncoding::Phred33,
        skip: 0,
        qupto: u64::MAX,
        trim5: 0,
        trim3: 0,

        policy: AlignPolicy::MaqSeed {
            seed_mms: 2,
            seed_len: 28,
            maq_err: 70,
            maq_round: true,
        },
        minins: 0,
        maxins: 250,
        orient: PairOrient::Fr,
        nofw: false,
        norc: false,
        maxbts: 125,
        pairtries: 100,

        report_k: 1,
        report_all: false,
        max_report_m: None,
        max_report_cap_m: None,
        best: false,
        strata: false,

        sam: false,
        sam_nohead: false,
        sam_nosq: false,
        sam_rg: Vec::new(),
        mapq: 255,
        offbase: 0,
        fullref: false,
        refidx: false,
        suppress_cols: Vec::new(),
        quiet: false,
        time_report: false,
        al_file: None,
        un_file: None,
        max_file: None,

        threads: 1,
        seed: 0,
        device: DeviceMode::Cpu,
        simd: SimdMode::Auto,
        raw_cmdline,

        show_help: false,
        show_version: false,
    };

    let mut v_mode: Option<u32> = None;
    let mut n_mode: Option<u32> = None;
    let mut seed_len: u32 = 28;
    let mut maq_err: u32 = 70;
    let mut maq_round: bool = true;
    let mut maxbts_set = false;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                cfg.show_help = true;
                return Ok(cfg);
            }
            "--version" => {
                cfg.show_version = true;
                return Ok(cfg);
            }
            "-q" => cfg.input_format = InputFormat::Fastq,
            "-f" => cfg.input_format = InputFormat::Fasta,
            "-r" => cfg.input_format = InputFormat::Raw,
            "-c" => cfg.input_format = InputFormat::Cmdline,
            "-C" => return Err("colorspace (-C) mode is not supported".into()),
            "-1" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| "missing argument for -1".to_string())?;
                cfg.mates1.extend(split_csv(s));
            }
            "-2" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| "missing argument for -2".to_string())?;
                cfg.mates2.extend(split_csv(s));
            }
            "--12" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| "missing argument for --12".to_string())?;
                cfg.tab12.extend(split_csv(s));
            }
            "-s" | "--skip" => {
                i += 1;
                cfg.skip = parse_u64_flag(a, args.get(i))?;
            }
            "-u" | "--qupto" => {
                i += 1;
                cfg.qupto = parse_u64_flag(a, args.get(i))?;
            }
            "-5" | "--trim5" => {
                i += 1;
                cfg.trim5 = parse_usize_flag(a, args.get(i))?;
            }
            "-3" | "--trim3" => {
                i += 1;
                cfg.trim3 = parse_usize_flag(a, args.get(i))?;
            }
            "--phred33-quals" => cfg.qual_encoding = QualEncoding::Phred33,
            "--phred64-quals" | "--solexa1.3-quals" => cfg.qual_encoding = QualEncoding::Phred64,
            "--solexa-quals" => cfg.qual_encoding = QualEncoding::Solexa,
            "--integer-quals" => cfg.qual_encoding = QualEncoding::Integer,

            "-v" => {
                i += 1;
                let v = parse_u32_flag(a, args.get(i))?;
                if v > 3 {
                    return Err(format!("-v must be in 0..=3, got {v}"));
                }
                v_mode = Some(v);
            }
            "-n" | "--seedmms" => {
                i += 1;
                let n = parse_u32_flag(a, args.get(i))?;
                if n > 3 {
                    return Err(format!("-n must be in 0..=3, got {n}"));
                }
                n_mode = Some(n);
            }
            "-e" | "--maqerr" => {
                i += 1;
                maq_err = parse_u32_flag(a, args.get(i))?;
                if maq_err == 0 {
                    return Err("-e/--maqerr must be >= 1".into());
                }
            }
            "-l" | "--seedlen" => {
                i += 1;
                seed_len = parse_u32_flag(a, args.get(i))?;
                if seed_len < 5 {
                    return Err(format!("-l/--seedlen must be >= 5, got {seed_len}"));
                }
            }
            "--nomaqround" => maq_round = false,
            "-I" | "--minins" => {
                i += 1;
                cfg.minins = parse_u32_flag(a, args.get(i))?;
            }
            "-X" | "--maxins" => {
                i += 1;
                cfg.maxins = parse_u32_flag(a, args.get(i))?;
            }
            "--fr" => cfg.orient = PairOrient::Fr,
            "--rf" => cfg.orient = PairOrient::Rf,
            "--ff" => cfg.orient = PairOrient::Ff,
            "--nofw" => cfg.nofw = true,
            "--norc" => cfg.norc = true,
            "--maxbts" => {
                i += 1;
                cfg.maxbts = parse_u32_flag(a, args.get(i))?;
                maxbts_set = true;
            }
            "--pairtries" => {
                i += 1;
                cfg.pairtries = parse_u32_flag(a, args.get(i))?;
            }
            "-y" | "--tryhard" => {
                cfg.maxbts = u32::MAX;
                maxbts_set = true;
            }
            "--chunkmbs" => {
                i += 1;
                let _ = parse_u32_flag(a, args.get(i))?;
            }

            "-k" => {
                i += 1;
                cfg.report_k = parse_u32_flag(a, args.get(i))?;
                if cfg.report_k == 0 {
                    return Err("-k must be >= 1".into());
                }
            }
            "-a" | "--all" => cfg.report_all = true,
            "-m" => {
                i += 1;
                let m = parse_u32_flag(a, args.get(i))?;
                if m == 0 {
                    return Err("-m must be >= 1".into());
                }
                cfg.max_report_m = Some(m);
            }
            "-M" => {
                i += 1;
                let m = parse_u32_flag(a, args.get(i))?;
                if m == 0 {
                    return Err("-M must be >= 1".into());
                }
                cfg.max_report_cap_m = Some(m);
            }
            "--best" => cfg.best = true,
            "--strata" => cfg.strata = true,

            "-t" | "--time" => cfg.time_report = true,
            "-B" | "--offbase" => {
                i += 1;
                cfg.offbase = parse_u32_flag(a, args.get(i))?;
            }
            "--quiet" => cfg.quiet = true,
            "--fullref" => cfg.fullref = true,
            "--refidx" => cfg.refidx = true,
            "--al" => {
                i += 1;
                cfg.al_file = Some(args.get(i).ok_or("missing arg for --al")?.clone());
            }
            "--un" => {
                i += 1;
                cfg.un_file = Some(args.get(i).ok_or("missing arg for --un")?.clone());
            }
            "--max" => {
                i += 1;
                cfg.max_file = Some(args.get(i).ok_or("missing arg for --max")?.clone());
            }
            "--suppress" => {
                i += 1;
                let s = args.get(i).ok_or("missing arg for --suppress")?;
                for part in s.split(',') {
                    let c = part
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --suppress column: {part}"))?;
                    cfg.suppress_cols.push(c);
                }
            }
            "-S" | "--sam" => cfg.sam = true,
            "--sam-nohead" => cfg.sam_nohead = true,
            "--sam-nosq" => cfg.sam_nosq = true,
            "--sam-RG" => {
                i += 1;
                cfg.sam_rg.push(args.get(i).ok_or("missing arg for --sam-RG")?.clone());
            }
            "--mapq" => {
                i += 1;
                let q = parse_u32_flag(a, args.get(i))?;
                if q > 255 {
                    return Err(format!("--mapq must be 0..=255, got {q}"));
                }
                cfg.mapq = q as u8;
            }
            "-o" | "--offrate" => {
                i += 1;
                let _ = parse_u32_flag(a, args.get(i))?;
            }
            "-p" | "--threads" => {
                i += 1;
                cfg.threads = parse_usize_flag(a, args.get(i))?.max(1);
            }
            "--mm" | "--shmem" | "--verbose" => {}
            "--seed" => {
                i += 1;
                cfg.seed = parse_u64_flag(a, args.get(i))?;
            }

            // FastBio extensions
            "--device" => {
                i += 1;
                let s = args.get(i).ok_or("missing arg for --device")?;
                cfg.device = match s.as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device: {s} (expected cpu|gpu|auto)")),
                };
            }
            "--gpu" => {
                i += 1;
                let v = parse_u32_flag(a, args.get(i))?;
                cfg.device = match v {
                    0 => DeviceMode::Cpu,
                    1 => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu: {v} (expected 0 or 1)")),
                };
            }
            "--simd" => {
                i += 1;
                let s = args.get(i).ok_or("missing arg for --simd")?;
                cfg.simd = match s.as_str() {
                    "auto" => SimdMode::Auto,
                    "avx512" => SimdMode::Avx512,
                    "avx2" => SimdMode::Avx2,
                    "scalar" => SimdMode::Scalar,
                    _ => return Err(format!("invalid --simd: {s}")),
                };
            }
            s if s.starts_with('-') && s.len() > 1 => {
                // Support short flags with glued values like -v2, -p8, -k5, -m1, -n2, -l28, -e70
                if let Some(rest) = s.strip_prefix("-v") {
                    let v = rest.parse::<u32>().map_err(|_| format!("invalid flag: {s}"))?;
                    if v > 3 {
                        return Err(format!("-v must be in 0..=3, got {v}"));
                    }
                    v_mode = Some(v);
                } else if let Some(rest) = s.strip_prefix("-n") {
                    let n = rest.parse::<u32>().map_err(|_| format!("invalid flag: {s}"))?;
                    if n > 3 {
                        return Err(format!("-n must be in 0..=3, got {n}"));
                    }
                    n_mode = Some(n);
                } else if let Some(rest) = s.strip_prefix("-p") {
                    cfg.threads = rest
                        .parse::<usize>()
                        .map_err(|_| format!("invalid flag: {s}"))?
                        .max(1);
                } else if let Some(rest) = s.strip_prefix("-k") {
                    cfg.report_k = rest
                        .parse::<u32>()
                        .map_err(|_| format!("invalid flag: {s}"))?;
                    if cfg.report_k == 0 {
                        return Err("-k must be >= 1".into());
                    }
                } else if let Some(rest) = s.strip_prefix("-m") {
                    let m = rest.parse::<u32>().map_err(|_| format!("invalid flag: {s}"))?;
                    if m == 0 {
                        return Err("-m must be >= 1".into());
                    }
                    cfg.max_report_m = Some(m);
                } else if let Some(rest) = s.strip_prefix("-M") {
                    let m = rest.parse::<u32>().map_err(|_| format!("invalid flag: {s}"))?;
                    if m == 0 {
                        return Err("-M must be >= 1".into());
                    }
                    cfg.max_report_cap_m = Some(m);
                } else if let Some(rest) = s.strip_prefix("-l") {
                    seed_len = rest.parse::<u32>().map_err(|_| format!("invalid flag: {s}"))?;
                } else if let Some(rest) = s.strip_prefix("-e") {
                    maq_err = rest.parse::<u32>().map_err(|_| format!("invalid flag: {s}"))?;
                } else if let Some(rest) = s.strip_prefix("-I") {
                    cfg.minins = rest.parse::<u32>().map_err(|_| format!("invalid flag: {s}"))?;
                } else if let Some(rest) = s.strip_prefix("-X") {
                    cfg.maxins = rest.parse::<u32>().map_err(|_| format!("invalid flag: {s}"))?;
                } else {
                    return Err(format!("unknown bowtie option: {s}"));
                }
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }

    if cfg.strata && !cfg.best {
        return Err("--strata requires --best".into());
    }
    if cfg.max_report_cap_m.is_some() && !cfg.best {
        return Err("-M requires --best".into());
    }
    if !maxbts_set && cfg.best {
        cfg.maxbts = 800;
    }

    if let Some(v) = v_mode {
        cfg.policy = AlignPolicy::EndToEnd(v);
    } else {
        cfg.policy = AlignPolicy::MaqSeed {
            seed_mms: n_mode.unwrap_or(2),
            seed_len,
            maq_err,
            maq_round,
        };
    }

    let has_pe = !cfg.mates1.is_empty() || !cfg.mates2.is_empty();
    if has_pe && cfg.mates1.len() != cfg.mates2.len() {
        return Err("-1 and -2 must specify the same number of mate files/sequences".into());
    }
    let has_tab12 = !cfg.tab12.is_empty();

    if pos.is_empty() {
        return Err(
            "Usage: bowtie [options]* <ebwt> {-1 <m1> -2 <m2> | --12 <r> | <s>} [<hit>]".into(),
        );
    }
    cfg.ebwt_base = pos[0].clone();
    if has_pe || has_tab12 {
        if pos.len() == 2 {
            cfg.hit_file = Some(pos[1].clone());
        } else if pos.len() > 2 {
            return Err("too many positional arguments for paired-end alignment".into());
        }
    } else {
        if pos.len() < 2 {
            return Err("missing query input file(s) or sequence(s)".into());
        }
        cfg.singles = split_csv(&pos[1]);
        if pos.len() == 3 {
            cfg.hit_file = Some(pos[2].clone());
        } else if pos.len() > 3 {
            return Err("too many positional arguments".into());
        }
    }

    Ok(cfg)
}

pub fn print_bowtie_help() {
    println!(
        "Usage:
  bowtie [options]* <ebwt> {{-1 <m1> -2 <m2> | --12 <r> | <s>}} [<hit>]

Input:
  -q                 query input files are FASTQ .fq/.fastq[.gz] (default)
  -f                 query input files are (multi-)FASTA .fa/.mfa[.gz]
  -r                 query input files are raw one-sequence-per-line
  -c                 query sequences given on cmd line
  -s/--skip <int>    skip the first <int> reads/pairs
  -u/--qupto <int>   stop after first <int> reads/pairs
  -5/--trim5 <int>   trim <int> bases from 5' end
  -3/--trim3 <int>   trim <int> bases from 3' end
  --phred33-quals    Phred+33 qualities (default)
  --phred64-quals    Phred+64 qualities (same as --solexa1.3-quals)
Alignment:
  -v <int>           report end-to-end hits w/ <=v mismatches (0..3)
  -n/--seedmms <int> max mismatches in seed (0..3, default: 2)
  -e/--maqerr <int>  max sum of mismatch quals for -n (default: 70)
  -l/--seedlen <int> seed length for -n (default: 28)
  --nomaqround       disable Maq quality rounding
  -I/--minins <int>  minimum insert size for paired-end (default: 0)
  -X/--maxins <int>  maximum insert size for paired-end (default: 250)
  --fr/--rf/--ff     mate orientation (default: --fr)
  --nofw/--norc      skip forward/reverse-complement reference strand
Reporting:
  -k <int>           report up to <int> alignments per read (default: 1)
  -a/--all           report all valid alignments per read
  -m <int>           suppress all alignments if > <int> exist
  -M <int>           like -m, report 1 hit (MAPQ=0); requires --best
  --best             report alignments in best-to-worst stratum order
  --strata           only report alignments in the best stratum (requires --best)
Output:
  -S/--sam           write hits in SAM format
  --sam-nohead       suppress SAM header lines
  --sam-nosq         suppress SAM @SQ lines
  --al/--un/--max    write aligned/unaligned/suppressed reads to file
  --quiet            print nothing but alignments
Performance & Acceleration:
  -p/--threads <int> number of alignment threads (default: 1)
  --device <mode>    compute device: cpu (default), gpu, or auto
  --gpu <0|1>        shorthand for --device cpu (0) or --device gpu (1)
  --simd <mode>      CPU SIMD level: auto, avx512, avx2, scalar
  --version          print version information and quit
  -h/--help          print this usage message"
    );
}

pub fn print_build_help() {
    println!(
        "Usage: bowtie-build [options]* <reference_in> <ebwt_outfile_base>
Options:
  -f                 reference files are FASTA[.gz] (default)
  -c                 reference sequences given on command line
  -o/--offrate <int> SA sampled every 2^offRate BWT chars (default: 5)
  -t/--ftabchars <n> chars in initial lookup table (default: 10)
  --ntoa             convert Ns in reference to As
  -r/--noref         skip writing .3/.4.ebwt
  -3/--justref       only write .3/.4.ebwt
  -q/--quiet         suppress progress messages
  --threads <int>    worker threads for index building
  --version          print version information and quit
  -h/--help          print this usage message"
    );
}
