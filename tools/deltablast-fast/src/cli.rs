//! Drop-in NCBI BLAST+ 2.9.0 `deltablast` CLI parser with fail-closed validation.
//!
//! Pure CPU by default (`--device cpu`, 0 MiB VRAM, zero CUDA init).
//! Opt-in GPU acceleration via `--device gpu`, `--gpu 1`, or `--device auto`.

use std::path::PathBuf;

use crate::output::{parse_outfmt, OutFmtSpec};
use crate::seg::SegParams;
use crate::simd::{SIMD_AUTO, SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevicePref {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub query: PathBuf,
    pub query_loc: Option<(usize, usize)>,
    pub db: Option<String>,
    pub subject: Option<PathBuf>,
    pub rpsdb: String,
    pub domain_inclusion_ethresh: f64,
    pub show_domain_hits: bool,
    pub out: Option<PathBuf>,
    pub outfmt: OutFmtSpec,
    pub out_pssm: Option<PathBuf>,
    pub out_ascii_pssm: Option<PathBuf>,
    pub save_pssm_after_last_round: bool,
    pub save_each_pssm: bool,
    pub num_iterations: usize,
    pub inclusion_ethresh: f64,
    pub pseudocount: i32,
    pub evalue: f64,
    pub max_target_seqs: usize,
    pub max_hsps: Option<usize>,
    pub qcov_hsp_perc: f64,
    pub word_size: usize,
    pub threshold: i32,
    pub window_size: i32,
    pub gap_open: Option<i32>,
    pub gap_extend: Option<i32>,
    pub matrix: String,
    pub comp_based_stats: u8,
    pub seg: Option<SegParams>,
    pub xdrop_ungap: f64,
    pub xdrop_gap: f64,
    pub xdrop_gap_final: f64,
    pub gap_trigger: f64,
    pub dbsize: Option<i64>,
    pub searchsp: Option<i64>,
    pub num_descriptions: usize,
    pub num_alignments: usize,
    pub line_length: usize,
    pub num_threads: usize,
    pub device: DevicePref,
    pub gpu_id: i32,
    pub simd_mode: i32,
    pub show_info: bool,
}

#[allow(clippy::large_enum_variant)]
pub enum CliAction {
    Run(Config),
    PrintAndExit(String),
}

pub const VERSION_STR: &str = "0.2.0";

fn help_text() -> String {
    format!(
        "deltablast (deltablast-fast {VERSION_STR}, NCBI BLAST+ 2.9.0 drop-in)\n\
Usage: deltablast -rpsdb <domain_db> (-db <dbname> | -subject <file>) [-query <file>] [options]\n\
\n\
DELTA-BLAST options:\n\
  -rpsdb <name>                    Conserved domain RPS/DELTA database (default: cdd_delta; resolves $BLASTDB)\n\
  -domain_inclusion_ethresh <real> E-value threshold for CDD domain PSSM inclusion (default: 0.05)\n\
  -show_domain_hits                Display conserved domain alignments\n\
\n\
Core search options:\n\
  -query <file>                    Query protein FASTA or FASTA.gz (default: stdin '-')\n\
  -query_loc <start-stop>          1-based inclusive query subrange\n\
  -db <name>                       NCBI BLAST v4/v5 protein database prefix (resolves $BLASTDB)\n\
  -subject <file>                  Subject protein FASTA or FASTA.gz (incompatible with -db)\n\
  -out <file>                      Output file (default: stdout '-')\n\
  -outfmt <spec>                   0 (pairwise), 6 [cols] [delim=X], 7 [cols], 10 [cols] (default: 0)\n\
  -num_iterations <int>            Number of iterations (default: 1; 0 = until convergence)\n\
  -inclusion_ethresh <real>        E-value inclusion threshold for Round >= 2 PSSM (default: 0.002)\n\
  -pseudocount <int>               Pseudocount weight (default: 0 = auto)\n\
  -out_pssm <file>                 Write ASN.1 text PSSM checkpoint\n\
  -out_ascii_pssm <file>           Write NCBI ASCII PSSM table\n\
  -save_pssm_after_last_round      Save PSSM after the final iteration\n\
  -save_each_pssm                  Save PSSM after each iteration (<file>.<iter>)\n\
  -evalue <real>                   Expectation value threshold for saving hits (default: 10.0)\n\
  -max_target_seqs <int>           Maximum aligned target sequences per query (default: 500)\n\
  -max_hsps <int>                  Maximum HSPs per (query, subject) pair\n\
  -qcov_hsp_perc <real>            Minimum query coverage percentage per HSP (default: 0.0)\n\
  -word_size <int>                 Word size for seeding (default: 3)\n\
  -threshold <real>                Minimum neighborhood word score (default: 11)\n\
  -window_size <int>               Two-hit window size, 0 for one-hit (default: 40)\n\
  -matrix <name>                   Scoring matrix: BLOSUM62, BLOSUM80, BLOSUM45 (default: BLOSUM62)\n\
  -gapopen <int>                   Gap open penalty (default: 11)\n\
  -gapextend <int>                 Gap extend penalty (default: 1)\n\
  -comp_based_stats <0|1|2>        Composition-based statistics (default: 2)\n\
  -seg <yes|no|W L H>              Query SEG low-complexity filtering (default: no)\n\
  -xdrop_ungap <real>              Ungapped X-dropoff in bits (default: 7.0)\n\
  -xdrop_gap <real>                Preliminary gapped X-dropoff in bits (default: 15.0)\n\
  -xdrop_gap_final <real>          Final gapped X-dropoff in bits (default: 25.0)\n\
  -gap_trigger <real>              Ungapped bitscore trigger for gapping (default: 22.0)\n\
  -dbsize <int>                    Override effective database length\n\
  -searchsp <int>                  Override effective search space\n\
  -num_descriptions <int>          Pairwise descriptions count (default: 500)\n\
  -num_alignments <int>            Pairwise alignments count (default: 250)\n\
  -line_length <int>               Pairwise alignment wrap width (default: 60)\n\
  -num_threads <int>               CPU worker threads (default: 1)\n\
\n\
FastBio acceleration options:\n\
  --device <cpu|gpu|auto>          Execution backend (default: cpu; 0 MiB VRAM unless gpu/auto)\n\
  --gpu <0|1>                      Enable GPU (--gpu 1) or force CPU (--gpu 0)\n\
  --gpu-id <int>                   CUDA device index (default: 0)\n\
  --simd <auto|avx512|avx2|scalar> Select CPU SIMD backend (default: auto)\n\
  --info                           Print active CPU SIMD ISA and optional CUDA info\n\
  -version                         Print version\n\
  -h, -help                        Print this help\n"
    )
}

fn parse_seg(val: &str) -> Result<Option<SegParams>, String> {
    let lower = val.trim().to_ascii_lowercase();
    if lower == "no" || lower == "false" || lower == "0" {
        return Ok(None);
    }
    if lower == "yes" || lower == "true" || lower == "1" {
        return Ok(Some(SegParams::default()));
    }
    let parts: Vec<&str> = lower.split_whitespace().collect();
    if parts.len() == 3 {
        let w: usize = parts[0]
            .parse()
            .map_err(|_| format!("Invalid -seg window '{}'", parts[0]))?;
        let lo: f64 = parts[1]
            .parse()
            .map_err(|_| format!("Invalid -seg locut '{}'", parts[1]))?;
        let hi: f64 = parts[2]
            .parse()
            .map_err(|_| format!("Invalid -seg hicut '{}'", parts[2]))?;
        return Ok(Some(SegParams {
            window: w,
            locut: lo,
            hicut: hi,
        }));
    }
    Err(format!("Unsupported -seg specification '{val}'"))
}

fn parse_cbs(val: &str) -> Result<u8, String> {
    match val.trim() {
        "0" | "F" | "f" => Ok(0),
        "1" => Ok(1),
        "2" | "D" | "d" | "T" | "t" | "3" => Ok(2),
        other => Err(format!(
            "Unsupported -comp_based_stats '{other}' (expected 0, 1, 2, D, T, or F)"
        )),
    }
}

fn parse_query_loc(val: &str) -> Result<(usize, usize), String> {
    let (a, b) = val
        .split_once('-')
        .ok_or_else(|| format!("Invalid -query_loc '{val}' (expected start-stop)"))?;
    let s: usize = a
        .trim()
        .parse()
        .map_err(|_| format!("Invalid -query_loc start '{a}'"))?;
    let e: usize = b
        .trim()
        .parse()
        .map_err(|_| format!("Invalid -query_loc stop '{b}'"))?;
    if s == 0 || e < s {
        return Err(format!("Invalid -query_loc '{val}' (need 1 <= start <= stop)"));
    }
    Ok((s, e))
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    let mut idx = 1usize;
    if args.get(1).map(|s| s.as_str()) == Some("deltablast") {
        idx = 2;
    }

    let mut query: Option<PathBuf> = None;
    let mut query_loc: Option<(usize, usize)> = None;
    let mut db: Option<String> = None;
    let mut subject: Option<PathBuf> = None;
    let mut rpsdb = "cdd_delta".to_string();
    let mut domain_inclusion_ethresh = 0.05_f64;
    let mut show_domain_hits = false;
    let mut out: Option<PathBuf> = None;
    let mut outfmt_raw = "0".to_string();
    let mut out_pssm: Option<PathBuf> = None;
    let mut out_ascii_pssm: Option<PathBuf> = None;
    let mut save_pssm_after_last_round = false;
    let mut save_each_pssm = false;
    let mut num_iterations = 1usize;
    let mut inclusion_ethresh = 0.002_f64;
    let mut pseudocount = 0i32;
    let mut evalue = 10.0_f64;
    let mut max_target_seqs = 500usize;
    let mut max_hsps: Option<usize> = None;
    let mut qcov_hsp_perc = 0.0_f64;
    let mut word_size = 3usize;
    let mut threshold = 11i32;
    let mut window_size = 40i32;
    let mut gap_open: Option<i32> = None;
    let mut gap_extend: Option<i32> = None;
    let mut matrix = "BLOSUM62".to_string();
    let mut comp_based_stats = 2u8;
    let mut seg: Option<SegParams> = None;
    let mut xdrop_ungap = 7.0_f64;
    let mut xdrop_gap = 15.0_f64;
    let mut xdrop_gap_final = 25.0_f64;
    let mut gap_trigger = 22.0_f64;
    let mut dbsize: Option<i64> = None;
    let mut searchsp: Option<i64> = None;
    let mut num_descriptions = 500usize;
    let mut num_alignments = 250usize;
    let mut line_length = 60usize;
    let mut num_threads = 1usize;
    let mut device = DevicePref::Cpu;
    let mut gpu_id = 0i32;
    let mut simd_mode = SIMD_AUTO;
    let mut show_info = false;

    while idx < args.len() {
        let arg = args[idx].as_str();
        let next_val = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("Missing value for option '{flag}'"))
        };

        match arg {
            "-h" | "-help" | "--help" => {
                return Ok(CliAction::PrintAndExit(help_text()));
            }
            "-version" | "--version" => {
                return Ok(CliAction::PrintAndExit(format!(
                    "deltablast: 2.9.0+ (deltablast-fast {VERSION_STR})\n"
                )));
            }
            "--info" => {
                show_info = true;
            }
            "-query" => {
                query = Some(PathBuf::from(next_val(&mut idx, arg)?));
            }
            "-query_loc" => {
                query_loc = Some(parse_query_loc(&next_val(&mut idx, arg)?)?);
            }
            "-db" => {
                db = Some(next_val(&mut idx, arg)?);
            }
            "-subject" => {
                subject = Some(PathBuf::from(next_val(&mut idx, arg)?));
            }
            "-rpsdb" => {
                rpsdb = next_val(&mut idx, arg)?;
            }
            "-domain_inclusion_ethresh" => {
                let v = next_val(&mut idx, arg)?;
                domain_inclusion_ethresh = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -domain_inclusion_ethresh '{v}'"))?;
                if !domain_inclusion_ethresh.is_finite() || domain_inclusion_ethresh < 0.0 {
                    return Err("-domain_inclusion_ethresh must be >= 0".into());
                }
            }
            "-show_domain_hits" => {
                show_domain_hits = true;
            }
            "-out" => {
                let v = next_val(&mut idx, arg)?;
                out = if v == "-" { None } else { Some(PathBuf::from(v)) };
            }
            "-outfmt" => {
                outfmt_raw = next_val(&mut idx, arg)?;
            }
            "-out_pssm" => {
                out_pssm = Some(PathBuf::from(next_val(&mut idx, arg)?));
            }
            "-out_ascii_pssm" => {
                out_ascii_pssm = Some(PathBuf::from(next_val(&mut idx, arg)?));
            }
            "-save_pssm_after_last_round" => {
                save_pssm_after_last_round = true;
            }
            "-save_each_pssm" => {
                save_each_pssm = true;
            }
            "-num_iterations" => {
                let v = next_val(&mut idx, arg)?;
                num_iterations = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -num_iterations '{v}'"))?;
            }
            "-inclusion_ethresh" => {
                let v = next_val(&mut idx, arg)?;
                inclusion_ethresh = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -inclusion_ethresh '{v}'"))?;
                if !inclusion_ethresh.is_finite() || inclusion_ethresh < 0.0 {
                    return Err("-inclusion_ethresh must be >= 0".into());
                }
            }
            "-pseudocount" => {
                let v = next_val(&mut idx, arg)?;
                pseudocount = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid -pseudocount '{v}'"))?;
                if pseudocount < 0 {
                    return Err("-pseudocount must be >= 0".into());
                }
            }
            "-evalue" => {
                let v = next_val(&mut idx, arg)?;
                evalue = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -evalue '{v}'"))?;
                if !evalue.is_finite() || evalue <= 0.0 {
                    return Err("-evalue must be > 0".into());
                }
            }
            "-max_target_seqs" => {
                let v = next_val(&mut idx, arg)?;
                max_target_seqs = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -max_target_seqs '{v}'"))?;
                if max_target_seqs == 0 {
                    return Err("-max_target_seqs must be >= 1".into());
                }
            }
            "-max_hsps" => {
                let v = next_val(&mut idx, arg)?;
                let m = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -max_hsps '{v}'"))?;
                if m == 0 {
                    return Err("-max_hsps must be >= 1".into());
                }
                max_hsps = Some(m);
            }
            "-qcov_hsp_perc" => {
                let v = next_val(&mut idx, arg)?;
                qcov_hsp_perc = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -qcov_hsp_perc '{v}'"))?;
                if !qcov_hsp_perc.is_finite() || !(0.0..=100.0).contains(&qcov_hsp_perc) {
                    return Err("-qcov_hsp_perc must be in 0..=100".into());
                }
            }
            "-word_size" => {
                let v = next_val(&mut idx, arg)?;
                word_size = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -word_size '{v}'"))?;
                if word_size != 3 {
                    return Err(format!(
                        "Unsupported -word_size {word_size} (only -word_size 3 is supported)"
                    ));
                }
            }
            "-threshold" => {
                let v = next_val(&mut idx, arg)?;
                let tf = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -threshold '{v}'"))?;
                if !tf.is_finite() || tf < 0.0 {
                    return Err("-threshold must be >= 0".into());
                }
                threshold = tf.round() as i32;
            }
            "-window_size" => {
                let v = next_val(&mut idx, arg)?;
                window_size = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid -window_size '{v}'"))?;
                if window_size < 0 {
                    return Err("-window_size must be >= 0".into());
                }
            }
            "-gapopen" => {
                let v = next_val(&mut idx, arg)?;
                gap_open = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("Invalid -gapopen '{v}'"))?,
                );
            }
            "-gapextend" => {
                let v = next_val(&mut idx, arg)?;
                gap_extend = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("Invalid -gapextend '{v}'"))?,
                );
            }
            "-matrix" => {
                matrix = next_val(&mut idx, arg)?.to_ascii_uppercase();
            }
            "-comp_based_stats" => {
                comp_based_stats = parse_cbs(&next_val(&mut idx, arg)?)?;
            }
            "-seg" => {
                seg = parse_seg(&next_val(&mut idx, arg)?)?;
            }
            "-soft_masking" => {
                let _ = next_val(&mut idx, arg)?;
            }
            "-lcase_masking" | "-parse_deflines" | "-use_sw_tback" | "-show_gis" => {}
            "-xdrop_ungap" => {
                let v = next_val(&mut idx, arg)?;
                xdrop_ungap = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -xdrop_ungap '{v}'"))?;
            }
            "-xdrop_gap" => {
                let v = next_val(&mut idx, arg)?;
                xdrop_gap = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -xdrop_gap '{v}'"))?;
            }
            "-xdrop_gap_final" => {
                let v = next_val(&mut idx, arg)?;
                xdrop_gap_final = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -xdrop_gap_final '{v}'"))?;
            }
            "-gap_trigger" => {
                let v = next_val(&mut idx, arg)?;
                gap_trigger = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -gap_trigger '{v}'"))?;
            }
            "-dbsize" => {
                let v = next_val(&mut idx, arg)?;
                let d = v
                    .parse::<i64>()
                    .map_err(|_| format!("Invalid -dbsize '{v}'"))?;
                if d <= 0 {
                    return Err("-dbsize must be > 0".into());
                }
                dbsize = Some(d);
            }
            "-searchsp" => {
                let v = next_val(&mut idx, arg)?;
                let s = v
                    .parse::<i64>()
                    .map_err(|_| format!("Invalid -searchsp '{v}'"))?;
                if s <= 0 {
                    return Err("-searchsp must be > 0".into());
                }
                searchsp = Some(s);
            }
            "-num_descriptions" => {
                let v = next_val(&mut idx, arg)?;
                num_descriptions = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -num_descriptions '{v}'"))?;
            }
            "-num_alignments" => {
                let v = next_val(&mut idx, arg)?;
                num_alignments = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -num_alignments '{v}'"))?;
            }
            "-line_length" => {
                let v = next_val(&mut idx, arg)?;
                line_length = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -line_length '{v}'"))?;
                if line_length == 0 {
                    return Err("-line_length must be >= 1".into());
                }
            }
            "-num_threads" => {
                let v = next_val(&mut idx, arg)?;
                num_threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -num_threads '{v}'"))?;
                if num_threads == 0 {
                    return Err("-num_threads must be >= 1".into());
                }
            }
            "--device" => {
                let v = next_val(&mut idx, arg)?.to_ascii_lowercase();
                device = match v.as_str() {
                    "cpu" => DevicePref::Cpu,
                    "gpu" => DevicePref::Gpu,
                    "auto" => DevicePref::Auto,
                    _ => return Err(format!("Invalid --device '{v}' (expected cpu, gpu, or auto)")),
                };
            }
            "--gpu" => {
                let v = next_val(&mut idx, arg)?;
                match v.as_str() {
                    "0" | "false" | "no" => {
                        device = DevicePref::Cpu;
                    }
                    "1" | "true" | "yes" => {
                        device = DevicePref::Gpu;
                    }
                    _ => {
                        return Err(format!("Invalid --gpu '{v}' (expected 0 or 1)"));
                    }
                }
            }
            "--gpu-id" => {
                let v = next_val(&mut idx, arg)?;
                gpu_id = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid --gpu-id '{v}'"))?;
                if gpu_id < 0 {
                    return Err("--gpu-id must be >= 0".into());
                }
            }
            "--simd" => {
                let v = next_val(&mut idx, arg)?.to_ascii_lowercase();
                simd_mode = match v.as_str() {
                    "auto" => SIMD_AUTO,
                    "scalar" => SIMD_SCALAR,
                    "avx2" => SIMD_AVX2,
                    "avx512" => SIMD_AVX512,
                    _ => {
                        return Err(format!(
                            "Invalid --simd '{v}' (expected auto, avx512, avx2, or scalar)"
                        ));
                    }
                };
            }
            other => {
                return Err(format!(
                    "Unknown or unsupported argument '{other}'. Run with -help for usage."
                ));
            }
        }
        idx += 1;
    }

    if show_info {
        let outfmt = parse_outfmt(&outfmt_raw)?;
        return Ok(CliAction::Run(Config {
            query: query.unwrap_or_else(|| PathBuf::from("-")),
            query_loc,
            db,
            subject,
            rpsdb,
            domain_inclusion_ethresh,
            show_domain_hits,
            out,
            outfmt,
            out_pssm,
            out_ascii_pssm,
            save_pssm_after_last_round,
            save_each_pssm,
            num_iterations,
            inclusion_ethresh,
            pseudocount,
            evalue,
            max_target_seqs,
            max_hsps,
            qcov_hsp_perc,
            word_size,
            threshold,
            window_size,
            gap_open,
            gap_extend,
            matrix,
            comp_based_stats,
            seg,
            xdrop_ungap,
            xdrop_gap,
            xdrop_gap_final,
            gap_trigger,
            dbsize,
            searchsp,
            num_descriptions,
            num_alignments,
            line_length,
            num_threads,
            device,
            gpu_id,
            simd_mode,
            show_info: true,
        }));
    }

    if db.is_some() && subject.is_some() {
        return Err("Options -db and -subject are mutually exclusive".into());
    }
    if db.is_none() && subject.is_none() {
        return Err("Either -db <database> or -subject <fasta> must be specified".into());
    }
    if show_domain_hits && subject.is_some() {
        return Err("Option -show_domain_hits is incompatible with -subject".into());
    }
    if rpsdb.trim().is_empty() {
        return Err("Option -rpsdb must not be empty".into());
    }

    let outfmt = parse_outfmt(&outfmt_raw)?;

    Ok(CliAction::Run(Config {
        query: query.unwrap_or_else(|| PathBuf::from("-")),
        query_loc,
        db,
        subject,
        rpsdb,
        domain_inclusion_ethresh,
        show_domain_hits,
        out,
        outfmt,
        out_pssm,
        out_ascii_pssm,
        save_pssm_after_last_round,
        save_each_pssm,
        num_iterations,
        inclusion_ethresh,
        pseudocount,
        evalue,
        max_target_seqs,
        max_hsps,
        qcov_hsp_perc,
        word_size,
        threshold,
        window_size,
        gap_open,
        gap_extend,
        matrix,
        comp_based_stats,
        seg,
        xdrop_ungap,
        xdrop_gap,
        xdrop_gap_final,
        gap_trigger,
        dbsize,
        searchsp,
        num_descriptions,
        num_alignments,
        line_length,
        num_threads,
        device,
        gpu_id,
        simd_mode,
        show_info: false,
    }))
}
