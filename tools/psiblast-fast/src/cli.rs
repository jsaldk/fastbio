//! Drop-in NCBI BLAST+ 2.9.0 `psiblast` CLI parser with fail-closed validation.
//!
//! Pure CPU by default (`--device cpu`, 0 MiB VRAM, zero CUDA init).
//! Opt-in GPU acceleration via `--device gpu`, `--gpu 1`, or `--device auto`.

use std::path::PathBuf;

use crate::output::{parse_outfmt, OutFmtSpec};
use crate::seg::SegParams;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevicePref {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub enum QueryInput {
    Fasta(PathBuf),
    InMsa(PathBuf),
    InPssm(PathBuf),
}

#[derive(Clone, Debug)]
pub struct Config {
    pub input: QueryInput,
    pub msa_master_idx: usize, // 0-based internal (CLI is 1-based, default 1)
    pub ignore_msa_master: bool,
    pub db: Option<String>,
    pub subject: Option<PathBuf>,
    pub out: Option<PathBuf>,
    pub outfmt: OutFmtSpec,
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
    pub num_threads: usize,
    pub device: DevicePref,
    pub gpu_id: i32,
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
        "psiblast (psiblast-fast {VERSION_STR}, NCBI BLAST+ 2.9.0 drop-in)\n\
Usage: psiblast (-query <file> | -in_msa <file> | -in_pssm <file>) (-db <dbname> | -subject <file>) [options]\n\
\n\
Core options:\n\
  -query <file>                 Query protein FASTA or FASTA.gz (default: stdin '-')\n\
  -in_msa <file>                Aligned protein FASTA MSA to build initial PSSM\n\
  -msa_master_idx <int>         1-based master sequence index in -in_msa (default: 1)\n\
  -in_pssm <file>               Initial PSSM file (NCBI ASCII PSSM or ASN.1 text checkpoint)\n\
  -db <name>                    NCBI BLAST v4/v5 protein database prefix\n\
  -subject <file>               Subject protein FASTA or FASTA.gz\n\
  -out <file>                   Output file (default: stdout '-')\n\
  -outfmt <spec>                6 [cols...] (tabular) or 7 [cols...] (commented tabular)\n\
  -out_ascii_pssm <file>        Write final NCBI ASCII PSSM table\n\
  -save_pssm_after_last_round   Compute & save PSSM after the final iteration\n\
  -save_each_pssm               Save ASCII PSSM after each iteration (<file>.<iter>)\n\
  -num_iterations <int>         Number of PSI-BLAST iterations (default: 1; 0 = until convergence)\n\
  -inclusion_ethresh <real>     E-value inclusion threshold for PSSM construction (default: 0.002)\n\
  -pseudocount <int>            Pseudocount weight beta (default: 0 = auto)\n\
  -evalue <real>                Expectation value threshold for saving hits (default: 10.0)\n\
  -max_target_seqs <int>        Maximum aligned target sequences per query (default: 500)\n\
  -max_hsps <int>               Maximum HSPs per (query, subject) pair\n\
  -qcov_hsp_perc <real>         Minimum query coverage percentage per HSP (default: 0.0)\n\
  -word_size <int>              Word size for seeding (default: 3)\n\
  -threshold <real>             Minimum neighborhood word score (default: 11)\n\
  -window_size <int>            Two-hit window size, 0 for one-hit (default: 40)\n\
  -matrix <name>                Scoring matrix: BLOSUM62, BLOSUM80, BLOSUM45 (default: BLOSUM62)\n\
  -gapopen <int>                Gap open penalty (default: 11)\n\
  -gapextend <int>              Gap extend penalty (default: 1)\n\
  -comp_based_stats <0|1|2>     Composition-based statistics (default: 2)\n\
  -seg <yes|no|W L H>           Query SEG low-complexity filtering (default: no)\n\
  -xdrop_ungap <real>           Ungapped X-dropoff in bits (default: 7.0)\n\
  -xdrop_gap <real>             Preliminary gapped X-dropoff in bits (default: 15.0)\n\
  -xdrop_gap_final <real>       Final gapped X-dropoff in bits (default: 25.0)\n\
  -gap_trigger <real>           Ungapped bitscore trigger for gapping (default: 22.0)\n\
  -dbsize <int>                 Override effective database length\n\
  -searchsp <int>               Override effective search space\n\
  -num_threads <int>            CPU worker threads (default: 1)\n\
  --device <cpu|gpu|auto>       Execution backend (default: cpu; 0 MiB VRAM unless gpu/auto)\n\
  --gpu <0|1|N>                 Enable GPU (--gpu 1) or select CUDA device index\n\
  --info                        Print active CPU SIMD ISA and optional CUDA info\n\
  -version                      Print version\n\
  -h, -help                     Print this help\n"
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

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    let mut idx = 1usize;
    if args.get(1).map(|s| s.as_str()) == Some("psiblast") {
        idx = 2;
    }

    let mut query: Option<PathBuf> = None;
    let mut in_msa: Option<PathBuf> = None;
    let mut in_pssm: Option<PathBuf> = None;
    let mut msa_master_idx = 1usize;
    let mut ignore_msa_master = false;
    let mut db: Option<String> = None;
    let mut subject: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut outfmt_raw = "6".to_string();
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
    let mut seg: Option<SegParams> = None; // NCBI psiblast default: -seg no
    let mut xdrop_ungap = 7.0_f64;
    let mut xdrop_gap = 15.0_f64;
    let mut xdrop_gap_final = 25.0_f64;
    let mut gap_trigger = 22.0_f64;
    let mut dbsize: Option<i64> = None;
    let mut searchsp: Option<i64> = None;
    let mut num_threads = 1usize;
    let mut device = DevicePref::Cpu; // PURE CPU BY DEFAULT!
    let mut gpu_id = 0i32;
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
                    "psiblast: 2.9.0+ (psiblast-fast {VERSION_STR})\n"
                )));
            }
            "--info" => {
                show_info = true;
            }
            "-query" => {
                query = Some(PathBuf::from(next_val(&mut idx, arg)?));
            }
            "-in_msa" => {
                in_msa = Some(PathBuf::from(next_val(&mut idx, arg)?));
            }
            "-msa_master_idx" => {
                let v = next_val(&mut idx, arg)?;
                msa_master_idx = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -msa_master_idx '{v}'"))?;
                if msa_master_idx == 0 {
                    return Err("-msa_master_idx must be >= 1".into());
                }
            }
            "-ignore_msa_master" => {
                ignore_msa_master = true;
            }
            "-in_pssm" => {
                in_pssm = Some(PathBuf::from(next_val(&mut idx, arg)?));
            }
            "-db" => {
                db = Some(next_val(&mut idx, arg)?);
            }
            "-subject" => {
                subject = Some(PathBuf::from(next_val(&mut idx, arg)?));
            }
            "-out" => {
                let v = next_val(&mut idx, arg)?;
                if v != "-" {
                    out = Some(PathBuf::from(v));
                }
            }
            "-outfmt" => {
                outfmt_raw = next_val(&mut idx, arg)?;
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
                if !inclusion_ethresh.is_finite() || inclusion_ethresh <= 0.0 {
                    return Err("-inclusion_ethresh must be a positive finite number".into());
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
                    return Err("-evalue must be a positive finite number".into());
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
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -max_hsps '{v}'"))?;
                if n == 0 {
                    return Err("-max_hsps must be >= 1".into());
                }
                max_hsps = Some(n);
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
                        "Unsupported -word_size {word_size} (psiblast-fast supports -word_size 3)"
                    ));
                }
            }
            "-threshold" => {
                let v = next_val(&mut idx, arg)?;
                let f = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -threshold '{v}'"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err("-threshold must be >= 0".into());
                }
                threshold = f.round() as i32;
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
                let g = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid -gapopen '{v}'"))?;
                if g < 0 {
                    return Err("-gapopen must be >= 0".into());
                }
                gap_open = Some(g);
            }
            "-gapextend" => {
                let v = next_val(&mut idx, arg)?;
                let g = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid -gapextend '{v}'"))?;
                if g < 0 {
                    return Err("-gapextend must be >= 0".into());
                }
                gap_extend = Some(g);
            }
            "-matrix" => {
                matrix = next_val(&mut idx, arg)?;
            }
            "-comp_based_stats" => {
                let v = next_val(&mut idx, arg)?;
                comp_based_stats = parse_cbs(&v)?;
            }
            "-seg" => {
                let v = next_val(&mut idx, arg)?;
                seg = parse_seg(&v)?;
            }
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
                let n = v
                    .parse::<i64>()
                    .map_err(|_| format!("Invalid -dbsize '{v}'"))?;
                if n <= 0 {
                    return Err("-dbsize must be > 0".into());
                }
                dbsize = Some(n);
            }
            "-searchsp" => {
                let v = next_val(&mut idx, arg)?;
                let n = v
                    .parse::<i64>()
                    .map_err(|_| format!("Invalid -searchsp '{v}'"))?;
                if n <= 0 {
                    return Err("-searchsp must be > 0".into());
                }
                searchsp = Some(n);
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
            "-soft_masking" => {
                let _ = next_val(&mut idx, arg)?;
            }
            "-parse_deflines" | "-use_sw_tback" | "-show_gis" => {}
            "--device" => {
                let v = next_val(&mut idx, arg)?.to_ascii_lowercase();
                device = match v.as_str() {
                    "cpu" => DevicePref::Cpu,
                    "gpu" | "cuda" => DevicePref::Gpu,
                    "auto" => DevicePref::Auto,
                    _ => return Err(format!("Unsupported --device '{v}' (expected cpu, gpu, or auto)")),
                };
            }
            "--gpu" => {
                let v = next_val(&mut idx, arg)?;
                let g = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid --gpu '{v}'"))?;
                if g < 0 {
                    return Err("--gpu must be >= 0".into());
                }
                if g == 0 {
                    device = DevicePref::Cpu;
                } else {
                    device = DevicePref::Gpu;
                    gpu_id = if g == 1 { 0 } else { g };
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
            other => {
                return Err(format!("Unknown or unsupported command-line option '{other}'"));
            }
        }
        idx += 1;
    }

    if show_info && db.is_none() && subject.is_none() && query.is_none() && in_msa.is_none() && in_pssm.is_none() {
        let mut msg = format!(
            "psiblast-fast {VERSION_STR}\nCPU SIMD ISA: {}\nDefault device: cpu (0 MiB VRAM)\n",
            crate::simd::isa_name()
        );
        if device != DevicePref::Cpu {
            match crate::cuda::CudaBackend::try_load(gpu_id) {
                Ok(b) => {
                    msg.push_str(&format!(
                        "CUDA backend: {} ({}, sm_{}{}, {} MiB VRAM)\n",
                        b.lib_path,
                        b.device_name,
                        b.cc_major,
                        b.cc_minor,
                        b.vram_bytes / (1024 * 1024)
                    ));
                }
                Err(e) => {
                    msg.push_str(&format!("CUDA backend: unavailable ({e})\n"));
                }
            }
        }
        return Ok(CliAction::PrintAndExit(msg));
    }

    // Validate mutually exclusive input options
    let n_inputs = usize::from(query.is_some())
        + usize::from(in_msa.is_some())
        + usize::from(in_pssm.is_some());
    if n_inputs > 1 {
        return Err("Options -query, -in_msa, and -in_pssm are mutually exclusive".into());
    }
    let input = if let Some(p) = in_msa {
        QueryInput::InMsa(p)
    } else if let Some(p) = in_pssm {
        QueryInput::InPssm(p)
    } else if let Some(p) = query {
        QueryInput::Fasta(p)
    } else {
        return Err("Missing input: specify -query <file>, -in_msa <file>, or -in_pssm <file>".into());
    };

    if db.is_some() && subject.is_some() {
        return Err("Options -db and -subject are mutually exclusive".into());
    }
    if db.is_none() && subject.is_none() {
        return Err("Missing target: specify -db <dbname> or -subject <file>".into());
    }

    let outfmt = parse_outfmt(&outfmt_raw)?;

    Ok(CliAction::Run(Config {
        input,
        msa_master_idx: msa_master_idx - 1,
        ignore_msa_master,
        db,
        subject,
        out,
        outfmt,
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
        num_threads,
        device,
        gpu_id,
        show_info,
    }))
}
