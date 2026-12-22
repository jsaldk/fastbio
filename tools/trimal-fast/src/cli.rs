use std::path::PathBuf;

use crate::alignment::Format;

#[derive(Debug, Clone)]
pub enum Action {
    Help,
    Version,
    Info,
    Run(Box<Config>),
}

#[derive(Debug, Clone)]
pub struct Config {
    pub infile: Option<PathBuf>,
    pub outfile: Option<PathBuf>,
    pub htmlout: Option<PathBuf>,
    pub matrix_file: Option<PathBuf>,

    pub out_format: Option<Format>,
    pub short_names: bool,
    pub keep_header: bool,
    pub keep_seqs: bool,
    pub complementary: bool,
    pub colnumbering: bool,
    pub terminal_only: bool,

    pub nogaps: bool,
    pub noallgaps: bool,
    pub gappyout: bool,
    pub strict: bool,
    pub strictplus: bool,
    pub automated1: bool,

    pub gap_threshold: Option<f32>,
    pub sim_threshold: Option<f32>,
    pub conserve: f32,

    pub res_overlap: Option<f32>,
    pub seq_overlap: Option<f32>,

    pub select_cols: Option<Vec<(usize, usize)>>,
    pub select_seqs: Option<Vec<(usize, usize)>>,

    pub clusters: Option<usize>,
    pub max_identity: Option<f32>,

    pub gap_window: i32,
    pub sim_window: i32,
    pub block_size: Option<usize>,

    pub sgc: bool,
    pub sgt: bool,
    pub ssc: bool,
    pub sst: bool,
    pub sident: bool,

    pub threads: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            infile: None,
            outfile: None,
            htmlout: None,
            matrix_file: None,
            out_format: None,
            short_names: false,
            keep_header: false,
            keep_seqs: false,
            complementary: false,
            colnumbering: false,
            terminal_only: false,
            nogaps: false,
            noallgaps: false,
            gappyout: false,
            strict: false,
            strictplus: false,
            automated1: false,
            gap_threshold: None,
            sim_threshold: None,
            conserve: 0.0,
            res_overlap: None,
            seq_overlap: None,
            select_cols: None,
            select_seqs: None,
            clusters: None,
            max_identity: None,
            gap_window: 0,
            sim_window: 0,
            block_size: None,
            sgc: false,
            sgt: false,
            ssc: false,
            sst: false,
            sident: false,
            threads: None,
        }
    }
}

pub fn parse_args(args: &[String]) -> Result<Action, String> {
    if args.len() <= 1 {
        return Ok(Action::Help);
    }
    if args.len() == 2 {
        match args[1].as_str() {
            "-h" | "--help" => return Ok(Action::Help),
            "--version" => return Ok(Action::Version),
            "--info" => return Ok(Action::Info),
            _ => {}
        }
    }

    let mut cfg = Config::default();
    let mut window_size: Option<i32> = None;
    let mut gap_window: Option<i32> = None;
    let mut sim_window: Option<i32> = None;

    let mut i = 1usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => return Ok(Action::Help),
            "--version" => return Ok(Action::Version),
            "--info" => return Ok(Action::Info),

            // Unsupported exotic modes: fail explicitly instead of silently ignoring.
            "-compareset" | "-forceselect" | "-backtrans" | "-ignorestopcodon"
            | "-splitbystopcodon" | "-ct" | "-conthreshold" | "-cw" | "-sfc" | "-sft" => {
                return Err(format!(
                    "option '{arg}' is not supported by trimal-fast; use upstream trimal for compareset/backtrans workflows"
                ));
            }

            "-in" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -in")?;
                cfg.infile = if v == "-" { None } else { Some(PathBuf::from(v)) };
            }
            "-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -out")?;
                cfg.outfile = if v == "-" { None } else { Some(PathBuf::from(v)) };
            }
            "-htmlout" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -htmlout")?;
                cfg.htmlout = Some(PathBuf::from(v));
            }
            "-matrix" => {
                i += 1;
                let v = args.get(i).ok_or("missing argument for -matrix")?;
                cfg.matrix_file = Some(PathBuf::from(v));
            }

            "-fasta" => {
                cfg.out_format = Some(Format::Fasta);
                cfg.short_names = false;
            }
            "-fasta_m10" => {
                cfg.out_format = Some(Format::Fasta);
                cfg.short_names = true;
            }
            "-clustal" => {
                cfg.out_format = Some(Format::Clustal);
                cfg.short_names = false;
            }
            "-phylip" => {
                cfg.out_format = Some(Format::Phylip);
                cfg.short_names = false;
            }
            "-phylip_m10" => {
                cfg.out_format = Some(Format::Phylip);
                cfg.short_names = true;
            }
            "-phylip_paml" => {
                cfg.out_format = Some(Format::PhylipPaml);
                cfg.short_names = false;
            }
            "-phylip_paml_m10" => {
                cfg.out_format = Some(Format::PhylipPaml);
                cfg.short_names = true;
            }
            "-phylip3.2" => {
                cfg.out_format = Some(Format::Phylip32);
                cfg.short_names = false;
            }
            "-phylip3.2_m10" => {
                cfg.out_format = Some(Format::Phylip32);
                cfg.short_names = true;
            }
            "-nexus" => {
                cfg.out_format = Some(Format::Nexus);
                cfg.short_names = false;
            }
            "-nbrf" => {
                cfg.out_format = Some(Format::Nbrf);
                cfg.short_names = false;
            }
            "-mega" => {
                cfg.out_format = Some(Format::Mega);
                cfg.short_names = false;
            }

            "-keepheader" => cfg.keep_header = true,
            "-keepseqs" => cfg.keep_seqs = true,
            "-complementary" => cfg.complementary = true,
            "-colnumbering" => cfg.colnumbering = true,
            "-terminalonly" => cfg.terminal_only = true,

            "-nogaps" => cfg.nogaps = true,
            "-noallgaps" => cfg.noallgaps = true,
            "-gappyout" => cfg.gappyout = true,
            "-strict" => cfg.strict = true,
            "-strictplus" => cfg.strictplus = true,
            "-automated1" => cfg.automated1 = true,

            "-gt" | "-gapthreshold" => {
                i += 1;
                let v: f64 = args
                    .get(i)
                    .ok_or("missing argument for -gt")?
                    .parse()
                    .map_err(|_| "invalid float for -gt")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err("-gt value must be in [0, 1]".to_string());
                }
                // trimAl computes (float)(1.0 - atof(arg)) in f64 then casts to f32.
                cfg.gap_threshold = Some((1.0f64 - v) as f32);
            }
            "-st" | "-simthreshold" => {
                i += 1;
                let v: f32 = args
                    .get(i)
                    .ok_or("missing argument for -st")?
                    .parse()
                    .map_err(|_| "invalid float for -st")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err("-st value must be in [0, 1]".to_string());
                }
                cfg.sim_threshold = Some(v);
            }
            "-cons" => {
                i += 1;
                let v: f32 = args
                    .get(i)
                    .ok_or("missing argument for -cons")?
                    .parse()
                    .map_err(|_| "invalid float for -cons")?;
                if !(0.0..=100.0).contains(&v) {
                    return Err("-cons value must be in [0, 100]".to_string());
                }
                cfg.conserve = v;
            }
            "-resoverlap" => {
                i += 1;
                let v: f32 = args
                    .get(i)
                    .ok_or("missing argument for -resoverlap")?
                    .parse()
                    .map_err(|_| "invalid float for -resoverlap")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err("-resoverlap value must be in [0, 1]".to_string());
                }
                cfg.res_overlap = Some(v);
            }
            "-seqoverlap" => {
                i += 1;
                let v: f32 = args
                    .get(i)
                    .ok_or("missing argument for -seqoverlap")?
                    .parse()
                    .map_err(|_| "invalid float for -seqoverlap")?;
                if !(0.0..=100.0).contains(&v) {
                    return Err("-seqoverlap value must be in [0, 100]".to_string());
                }
                cfg.seq_overlap = Some(v);
            }
            "-selectcols" => {
                let (ranges, next_i) = parse_brace_ranges(args, i + 1, "-selectcols")?;
                cfg.select_cols = Some(ranges);
                i = next_i;
                continue;
            }
            "-selectseqs" => {
                let (ranges, next_i) = parse_brace_ranges(args, i + 1, "-selectseqs")?;
                cfg.select_seqs = Some(ranges);
                i = next_i;
                continue;
            }
            "-clusters" => {
                i += 1;
                let v: usize = args
                    .get(i)
                    .ok_or("missing argument for -clusters")?
                    .parse()
                    .map_err(|_| "invalid integer for -clusters")?;
                if v == 0 {
                    return Err("-clusters must be >= 1".to_string());
                }
                cfg.clusters = Some(v);
            }
            "-maxidentity" => {
                i += 1;
                let v: f32 = args
                    .get(i)
                    .ok_or("missing argument for -maxidentity")?
                    .parse()
                    .map_err(|_| "invalid float for -maxidentity")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err("-maxidentity must be in [0, 1]".to_string());
                }
                cfg.max_identity = Some(v);
            }
            "-w" => {
                i += 1;
                let v: i32 = args
                    .get(i)
                    .ok_or("missing argument for -w")?
                    .parse()
                    .map_err(|_| "invalid integer for -w")?;
                if v < 0 {
                    return Err("-w must be >= 0".to_string());
                }
                window_size = Some(v);
            }
            "-gw" => {
                i += 1;
                let v: i32 = args
                    .get(i)
                    .ok_or("missing argument for -gw")?
                    .parse()
                    .map_err(|_| "invalid integer for -gw")?;
                if v < 0 {
                    return Err("-gw must be >= 0".to_string());
                }
                gap_window = Some(v);
            }
            "-sw" => {
                i += 1;
                let v: i32 = args
                    .get(i)
                    .ok_or("missing argument for -sw")?
                    .parse()
                    .map_err(|_| "invalid integer for -sw")?;
                if v < 0 {
                    return Err("-sw must be >= 0".to_string());
                }
                sim_window = Some(v);
            }
            "-block" => {
                i += 1;
                let v: usize = args
                    .get(i)
                    .ok_or("missing argument for -block")?
                    .parse()
                    .map_err(|_| "invalid integer for -block")?;
                cfg.block_size = Some(v);
            }
            "-sgc" => cfg.sgc = true,
            "-sgt" => cfg.sgt = true,
            "-ssc" => cfg.ssc = true,
            "-sst" => cfg.sst = true,
            "-sident" => cfg.sident = true,

            "-threads" | "--threads" | "-t" => {
                i += 1;
                let v: usize = args
                    .get(i)
                    .ok_or("missing argument for -threads")?
                    .parse()
                    .map_err(|_| "invalid integer for -threads")?;
                if v == 0 {
                    return Err("-threads must be >= 1".to_string());
                }
                cfg.threads = Some(v);
            }

            other => {
                if let Some(rest) = other.strip_prefix("--threads=") {
                    let v: usize = rest.parse().map_err(|_| "invalid integer for --threads")?;
                    if v == 0 {
                        return Err("--threads must be >= 1".to_string());
                    }
                    cfg.threads = Some(v);
                } else {
                    return Err(format!("unknown option '{other}'"));
                }
            }
        }
        i += 1;
    }

    let any_window = window_size.is_some() || gap_window.is_some() || sim_window.is_some();
    let any_auto = cfg.nogaps
        || cfg.noallgaps
        || cfg.gappyout
        || cfg.strict
        || cfg.strictplus
        || cfg.automated1;
    if any_window && any_auto {
        return Err("Not allowed in combination of window values.".to_string());
    }

    if let Some(w) = window_size {
        cfg.gap_window = w;
        cfg.sim_window = w;
    } else {
        cfg.gap_window = gap_window.unwrap_or(0);
        cfg.sim_window = sim_window.unwrap_or(0);
    }

    if cfg.res_overlap.is_some() != cfg.seq_overlap.is_some() {
        return Err("-resoverlap and -seqoverlap must be provided together".to_string());
    }

    Ok(Action::Run(Box::new(cfg)))
}

fn parse_brace_ranges(
    args: &[String],
    mut idx: usize,
    flag: &str,
) -> Result<(Vec<(usize, usize)>, usize), String> {
    let mut joined = String::new();
    let mut found_open = false;
    let mut found_close = false;

    while idx < args.len() {
        let tok = &args[idx];
        if !found_open {
            if let Some(after) = tok.strip_prefix('{') {
                found_open = true;
                if let Some(inner) = after.strip_suffix('}') {
                    joined.push_str(inner);
                    found_close = true;
                    idx += 1;
                    break;
                }
                joined.push_str(after);
                idx += 1;
                continue;
            } else {
                return Err(format!("{flag} expects '{{ n,l,m-k }}'"));
            }
        }
        if let Some(before) = tok.strip_suffix('}') {
            joined.push_str(before);
            found_close = true;
            idx += 1;
            break;
        }
        joined.push_str(tok);
        idx += 1;
    }

    if !found_open || !found_close {
        return Err(format!("{flag} missing closing '}}'"));
    }

    let mut ranges = Vec::new();
    for part in joined.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            let lo: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid range start '{a}' in {flag}"))?;
            let hi: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid range end '{b}' in {flag}"))?;
            if lo > hi {
                return Err(format!("invalid range '{lo}-{hi}' in {flag}"));
            }
            ranges.push((lo, hi));
        } else {
            let v: usize = part
                .parse()
                .map_err(|_| format!("invalid index '{part}' in {flag}"))?;
            ranges.push((v, v));
        }
    }
    ranges.sort_unstable();
    Ok((ranges, idx))
}

pub fn print_version() {
    println!("\ntrimAl v1.4.rev15 build[2013-12-17] (trimal-fast)\n");
}

pub fn print_help() {
    println!(
        "\ntrimAl v1.4.rev15 compatible (trimal-fast — native Rust + C SIMD)\n\n\
Basic usage:\n\
\ttrimal -in <inputfile> -out <outputfile> [options]\n\n\
Supported options:\n\
    -h, --help               Print this help.\n\
    --version                Print version.\n\
    --info                   Print detected CPU SIMD level and thread info.\n\
    -in <file>               Input alignment (fasta, clustal, phylip, phylip3.2, nexus, nbrf, mega; default stdin).\n\
    -out <file>              Output alignment (default stdout).\n\
    -htmlout <file>          Write HTML summary of trimmed alignment.\n\
    -matrix <file>           User-defined similarity matrix (default BLOSUM62 / NT identity).\n\
    -keepheader              Keep full FASTA header line.\n\
    -fasta / -fasta_m10      Output FASTA (or 10-char truncated names).\n\
    -clustal                 Output CLUSTAL.\n\
    -phylip / -phylip_m10    Output PHYLIP4 interleaved.\n\
    -phylip_paml / _m10      Output PAML-compatible PHYLIP.\n\
    -phylip3.2 / _m10        Output sequential PHYLIP 3.2.\n\
    -nexus / -nbrf / -mega   Output NEXUS, NBRF/PIR, or MEGA.\n\
    -automated1              Heuristic selector between gappyout and strict.\n\
    -gappyout                Automated gap-distribution trimming.\n\
    -strict / -strictplus    Automated gap + similarity trimming.\n\
    -nogaps / -noallgaps     Remove any-gap or all-gap columns.\n\
    -gt <x>                  1 - (fraction of gaps allowed), [0, 1].\n\
    -st <x>                  Minimum residue similarity score, [0, 1].\n\
    -cons <x>                Minimum percentage of columns to conserve, [0, 100].\n\
    -w / -gw / -sw <n>       Half-window size (all / gaps / similarity).\n\
    -block <n>               Minimum contiguous column block size.\n\
    -terminalonly            Only trim columns outside internal ungapped boundaries.\n\
    -resoverlap <x> -seqoverlap <y>  Remove spurious sequences.\n\
    -selectcols {{ ... }}      Remove selected 0-based columns/ranges.\n\
    -selectseqs {{ ... }}      Remove selected 0-based sequences/ranges.\n\
    -clusters <n> / -maxidentity <x>  Representative sequence clustering.\n\
    -complementary           Output complementary alignment.\n\
    -keepseqs                Keep all-gap sequences after trimming.\n\
    -colnumbering            Print #ColumnsMap correspondence.\n\
    -sgc / -sgt / -ssc / -sst / -sident  Print alignment statistics.\n\
    -threads <n>             Worker threads (extension; default auto).\n"
    );
}
