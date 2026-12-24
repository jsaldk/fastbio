//! Multi-call CLI parser for MEME Suite 4.11.x drop-in `fimo` and `mast`.

use std::path::Path;

use crate::cuda::probe_cuda_info;
use crate::simd::active_isa_name;

pub const VERSION: &str = "0.1.0";
pub const MEME_COMPAT_VERSION: &str = "4.11.3";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu(i32),
    Auto,
}

#[derive(Clone, Debug)]
pub enum ToolConfig {
    Fimo(FimoConfig),
    Mast(MastConfig),
}

#[derive(Clone, Debug)]
pub struct FimoConfig {
    pub motif_file: String,
    pub seq_file: String,
    pub thresh: f64,
    pub qv_thresh: bool,
    pub max_stored_scores: usize,
    pub norc: bool,
    pub max_strand: bool,
    pub motif_ids: Vec<String>,
    pub motif_pseudo: f64,
    pub bgfile: Option<String>,
    pub parse_genomic_coord: bool,
    pub no_qvalue: bool,
    pub skip_matched_sequence: bool,
    pub text: bool,
    pub out_dir: String,
    pub clobber: bool,
    pub verbosity: u8,
    pub alpha: f64,
    pub threads: usize,
    pub device: DeviceMode,
}

#[derive(Clone, Debug)]
pub struct MastConfig {
    pub motif_file: String,
    pub seq_file: String,
    pub ev_thresh: f64,
    pub mt_thresh: f64,
    pub hit_list: bool,
    pub nostatus: bool,
    pub norc: bool,
    pub sep: bool,
    pub comp: bool,
    pub bfile: Option<String>,
    pub motif_ids: Vec<String>,
    pub motif_indices: Vec<usize>,
    pub count: Option<usize>,
    pub mev: Option<f64>,
    pub best_only: bool,
    pub seqp: bool,
    pub weak: bool,
    pub text: bool,
    pub notext: bool,
    pub nohtml: bool,
    pub remcorr: bool,
    pub minseqs: Option<usize>,
    pub mv_name: Option<String>,
    pub df_name: Option<String>,
    pub out_dir: String,
    pub clobber: bool,
    pub threads: usize,
    pub device: DeviceMode,
    pub raw_cmdline: String,
}

#[derive(Clone, Debug)]
pub enum CliAction {
    PrintAndExit(String),
    Run(ToolConfig),
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn format_info() -> String {
    format!(
        "fimo-fast {VERSION} (MEME Suite {MEME_COMPAT_VERSION} compatible)\n\
         CPU SIMD ISA : {}\n\
         CPU threads  : {}\n\
         Default mode : --device cpu (0 MiB VRAM, zero CUDA init)\n\
         CUDA backend : {}\n",
        active_isa_name(),
        default_threads(),
        probe_cuda_info()
    )
}

fn fimo_usage() -> String {
    format!(
        "fimo-fast {VERSION} (MEME Suite {MEME_COMPAT_VERSION} drop-in fimo)\n\
         Usage: fimo [options] <motif file> <sequence file>\n\n\
         Upstream FIMO options:\n\
           --thresh <float>          output threshold (default 1e-4)\n\
           --qv-thresh               apply threshold to q-values instead of p-values\n\
           --max-stored-scores <int> max stored scores in directory mode (default 100000)\n\
           --norc                    do not score reverse complement DNA strand\n\
           --max-strand              keep only highest-scoring strand at each position\n\
           --motif <id>              scan only specified motif ID (repeatable)\n\
           --motif-pseudo <float>    pseudocount added to motif counts (default 0.1)\n\
           --bgfile <background>     motif-file | uniform | nrdb | <file> (default NRDB)\n\
           --parse-genomic-coord     parse UCSC chr:start-end genomic coordinates\n\
           --no-qvalue               do not compute q-values\n\
           --skip-matched-sequence   omit matched sequence column\n\
           --text                    write TSV hits to stdout (turns off q-values)\n\
           --o <dir>                 output directory (fail if exists)\n\
           --oc <dir>                output directory (overwrite allowed, default fimo_out)\n\
           --verbosity <1..4>        stderr verbosity (default 2)\n\
           --alpha <float>           prior weight (default 1.0)\n\
           --version                 print version and exit\n\n\
         Acceleration options:\n\
           -t, --threads <int>       CPU worker threads (default: all logical cores)\n\
           --device cpu|gpu|auto     execution backend (default: cpu, 0 MiB VRAM)\n\
           --gpu 0|1|N               0=cpu, 1=gpu:0, N=gpu:(N-1)\n\
           --info                    print CPU SIMD ISA and CUDA detection\n"
    )
}

fn mast_usage() -> String {
    format!(
        "fimo-fast {VERSION} (MEME Suite {MEME_COMPAT_VERSION} drop-in mast)\n\
         Usage: mast [options] <motif file> <sequence file>\n\n\
         Upstream MAST options:\n\
           -ev <float>               sequence E-value threshold (default 10.0)\n\
           -mt <float>               motif match p-value threshold (default 0.0001)\n\
           -hit_list                 print non-overlapping hits to stdout\n\
           -nostatus                 suppress progress messages\n\
           -norc                     do not score reverse complement DNA strand\n\
           -sep                      score reverse complement strand as separate sequence\n\
           -comp                     adjust p-values/E-values for sequence composition\n\
           -bfile <file>             background letter frequency file\n\
           -m <id>                   use only motif ID (repeatable)\n\
           -mi <idx>                 use only 1-based motif index (repeatable)\n\
           -c <count>                use only first <count> motifs (0 = all)\n\
           -mev <float>              use only motifs with E-value < <mev>\n\
           -best                     include only best motif per sequence\n\
           -seqp                     use sequence p-values for -mt threshold\n\
           -w                        show weak matches (mt < p < 10*mt) in diagrams\n\
           -text                     print mast.txt directly to stdout\n\
           -o <dir>                  output directory (fail if exists)\n\
           -oc <dir>                 output directory (overwrite allowed, default mast_out)\n\
           -notext / -nohtml / -remcorr / -minseqs <n> / -mv <name> / -df <name>\n\
           -version                  print version and exit\n\n\
         Acceleration options:\n\
           -t, --threads <int>       CPU worker threads (default: all logical cores)\n\
           --device cpu|gpu|auto     execution backend (default: cpu, 0 MiB VRAM)\n\
           --gpu 0|1|N               0=cpu, 1=gpu:0, N=gpu:(N-1)\n\
           --info                    print CPU SIMD ISA and CUDA detection\n"
    )
}

fn parse_device(val: &str) -> Result<DeviceMode, String> {
    match val {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu(0)),
        "auto" => Ok(DeviceMode::Auto),
        other => {
            if let Some(rest) = other.strip_prefix("gpu:").or_else(|| other.strip_prefix("cuda:")) {
                let id: i32 = rest
                    .parse()
                    .map_err(|_| format!("invalid --device value '{val}'"))?;
                if id < 0 {
                    return Err(format!("invalid negative GPU id in '{val}'"));
                }
                Ok(DeviceMode::Gpu(id))
            } else {
                Err(format!(
                    "invalid --device '{val}' (expected cpu, gpu, gpu:N, or auto)"
                ))
            }
        }
    }
}

fn parse_gpu_flag(val: &str) -> Result<DeviceMode, String> {
    let n: i32 = val
        .parse()
        .map_err(|_| format!("invalid --gpu value '{val}' (expected non-negative integer)"))?;
    if n < 0 {
        return Err(format!("invalid negative --gpu value '{val}'"));
    }
    if n == 0 {
        Ok(DeviceMode::Cpu)
    } else {
        Ok(DeviceMode::Gpu(n - 1))
    }
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    if args.is_empty() {
        return Err("missing argv[0]".into());
    }
    let prog = Path::new(&args[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("fimo-fast");

    let mut is_mast = matches!(prog, "mast" | "mast-fast" | "mast_fast");
    let mut start = 1usize;

    if args.len() >= 2 {
        match args[1].as_str() {
            "fimo" => {
                is_mast = false;
                start = 2;
            }
            "mast" => {
                is_mast = true;
                start = 2;
            }
            "--info" => return Ok(CliAction::PrintAndExit(format_info())),
            "--version" | "-version" => {
                return Ok(CliAction::PrintAndExit(format!(
                    "{MEME_COMPAT_VERSION} (fimo-fast {VERSION})\n"
                )));
            }
            "-h" | "--help" => {
                return Ok(CliAction::PrintAndExit(if is_mast {
                    mast_usage()
                } else {
                    fimo_usage()
                }));
            }
            _ => {}
        }
    }

    let rest = &args[start..];
    if is_mast {
        parse_mast_args(rest, args)
    } else {
        parse_fimo_args(rest)
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("option '{flag}' requires a value"));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

fn parse_fimo_args(args: &[String]) -> Result<CliAction, String> {
    let mut cfg = FimoConfig {
        motif_file: String::new(),
        seq_file: String::new(),
        thresh: 1e-4,
        qv_thresh: false,
        max_stored_scores: 100_000,
        norc: false,
        max_strand: false,
        motif_ids: Vec::new(),
        motif_pseudo: 0.1,
        bgfile: None,
        parse_genomic_coord: false,
        no_qvalue: false,
        skip_matched_sequence: false,
        text: false,
        out_dir: "fimo_out".to_string(),
        clobber: true,
        verbosity: 2,
        alpha: 1.0,
        threads: default_threads(),
        device: DeviceMode::Cpu,
    };

    let mut pos: Vec<String> = Vec::new();
    let mut i = 0usize;
    let mut end_opts = false;

    while i < args.len() {
        let a = args[i].as_str();
        if end_opts || !a.starts_with('-') || a == "-" {
            pos.push(a.to_string());
            i += 1;
            continue;
        }
        if a == "--" {
            end_opts = true;
            i += 1;
            continue;
        }
        match a {
            "-h" | "--help" => return Ok(CliAction::PrintAndExit(fimo_usage())),
            "--version" | "-version" => {
                return Ok(CliAction::PrintAndExit(format!(
                    "{MEME_COMPAT_VERSION} (fimo-fast {VERSION})\n"
                )));
            }
            "--info" => return Ok(CliAction::PrintAndExit(format_info())),
            "--thresh" => {
                let v = next_val(args, &mut i, a)?;
                let f: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid --thresh '{v}'"))?;
                if !f.is_finite() || f < 0.0 || f > 1.0 {
                    return Err(format!("--thresh must be in [0, 1], got {f}"));
                }
                cfg.thresh = f;
            }
            "--qv-thresh" => cfg.qv_thresh = true,
            "--max-stored-scores" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --max-stored-scores '{v}'"))?;
                if n == 0 {
                    return Err("--max-stored-scores must be >= 1".into());
                }
                cfg.max_stored_scores = n;
            }
            "--norc" => cfg.norc = true,
            "--max-strand" => cfg.max_strand = true,
            "--motif" => {
                cfg.motif_ids.push(next_val(args, &mut i, a)?.to_string());
            }
            "--motif-pseudo" => {
                let v = next_val(args, &mut i, a)?;
                let f: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid --motif-pseudo '{v}'"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("--motif-pseudo must be >= 0, got {f}"));
                }
                cfg.motif_pseudo = f;
            }
            "--bgfile" => {
                cfg.bgfile = Some(next_val(args, &mut i, a)?.to_string());
            }
            "--parse-genomic-coord" => cfg.parse_genomic_coord = true,
            "--no-qvalue" => cfg.no_qvalue = true,
            "--skip-matched-sequence" => cfg.skip_matched_sequence = true,
            "--text" => cfg.text = true,
            "--o" => {
                cfg.out_dir = next_val(args, &mut i, a)?.to_string();
                cfg.clobber = false;
            }
            "--oc" => {
                cfg.out_dir = next_val(args, &mut i, a)?.to_string();
                cfg.clobber = true;
            }
            "--verbosity" => {
                let v = next_val(args, &mut i, a)?;
                let n: u8 = v
                    .parse()
                    .map_err(|_| format!("invalid --verbosity '{v}'"))?;
                if !(1..=4).contains(&n) {
                    return Err(format!("--verbosity must be 1..4, got {n}"));
                }
                cfg.verbosity = n;
            }
            "--alpha" => {
                let v = next_val(args, &mut i, a)?;
                let f: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid --alpha '{v}'"))?;
                if !f.is_finite() || f <= 0.0 {
                    return Err(format!("--alpha must be > 0, got {f}"));
                }
                cfg.alpha = f;
            }
            "-t" | "--threads" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid {a} '{v}'"))?;
                if n == 0 {
                    return Err(format!("{a} must be >= 1"));
                }
                cfg.threads = n;
            }
            "--device" => {
                let v = next_val(args, &mut i, a)?;
                cfg.device = parse_device(v)?;
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                cfg.device = parse_gpu_flag(v)?;
            }
            "--psp" | "--prior-dist" => {
                return Err(format!(
                    "unsupported FIMO option '{a}' (positional priors not supported)"
                ));
            }
            other => {
                if let Some((flag, val)) = other.split_once('=') {
                    let mut expanded = vec![flag.to_string(), val.to_string()];
                    expanded.extend_from_slice(&args[i + 1..]);
                    // Handle --opt=val cleanly by dispatching known value flags
                    match flag {
                        "--thresh" => {
                            let f: f64 = val
                                .parse()
                                .map_err(|_| format!("invalid --thresh '{val}'"))?;
                            if !f.is_finite() || f < 0.0 || f > 1.0 {
                                return Err(format!("--thresh must be in [0, 1], got {f}"));
                            }
                            cfg.thresh = f;
                        }
                        "--max-stored-scores" => {
                            let n: usize = val
                                .parse()
                                .map_err(|_| format!("invalid --max-stored-scores '{val}'"))?;
                            if n == 0 {
                                return Err("--max-stored-scores must be >= 1".into());
                            }
                            cfg.max_stored_scores = n;
                        }
                        "--motif" => cfg.motif_ids.push(val.to_string()),
                        "--motif-pseudo" => {
                            let f: f64 = val
                                .parse()
                                .map_err(|_| format!("invalid --motif-pseudo '{val}'"))?;
                            if !f.is_finite() || f < 0.0 {
                                return Err(format!("--motif-pseudo must be >= 0, got {f}"));
                            }
                            cfg.motif_pseudo = f;
                        }
                        "--bgfile" => cfg.bgfile = Some(val.to_string()),
                        "--o" => {
                            cfg.out_dir = val.to_string();
                            cfg.clobber = false;
                        }
                        "--oc" => {
                            cfg.out_dir = val.to_string();
                            cfg.clobber = true;
                        }
                        "--verbosity" => {
                            let n: u8 = val
                                .parse()
                                .map_err(|_| format!("invalid --verbosity '{val}'"))?;
                            if !(1..=4).contains(&n) {
                                return Err(format!("--verbosity must be 1..4, got {n}"));
                            }
                            cfg.verbosity = n;
                        }
                        "--alpha" => {
                            let f: f64 = val
                                .parse()
                                .map_err(|_| format!("invalid --alpha '{val}'"))?;
                            if !f.is_finite() || f <= 0.0 {
                                return Err(format!("--alpha must be > 0, got {f}"));
                            }
                            cfg.alpha = f;
                        }
                        "--threads" => {
                            let n: usize = val
                                .parse()
                                .map_err(|_| format!("invalid --threads '{val}'"))?;
                            if n == 0 {
                                return Err("--threads must be >= 1".into());
                            }
                            cfg.threads = n;
                        }
                        "--device" => cfg.device = parse_device(val)?,
                        "--gpu" => cfg.device = parse_gpu_flag(val)?,
                        _ => return Err(format!("unrecognized fimo option '{other}'")),
                    }
                } else {
                    return Err(format!("unrecognized fimo option '{other}'"));
                }
            }
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err(format!(
            "fimo requires <motif file> <sequence file> (got {} positional args)",
            pos.len()
        ));
    }
    cfg.motif_file = pos[0].clone();
    cfg.seq_file = pos[1].clone();
    Ok(CliAction::Run(ToolConfig::Fimo(cfg)))
}

fn parse_mast_args(args: &[String], full_args: &[String]) -> Result<CliAction, String> {
    let mut cfg = MastConfig {
        motif_file: String::new(),
        seq_file: String::new(),
        ev_thresh: 10.0,
        mt_thresh: 0.0001,
        hit_list: false,
        nostatus: false,
        norc: false,
        sep: false,
        comp: false,
        bfile: None,
        motif_ids: Vec::new(),
        motif_indices: Vec::new(),
        count: None,
        mev: None,
        best_only: false,
        seqp: false,
        weak: false,
        text: false,
        notext: false,
        nohtml: false,
        remcorr: false,
        minseqs: None,
        mv_name: None,
        df_name: None,
        out_dir: "mast_out".to_string(),
        clobber: true,
        threads: default_threads(),
        device: DeviceMode::Cpu,
        raw_cmdline: full_args.join(" "),
    };

    let mut pos: Vec<String> = Vec::new();
    let mut i = 0usize;
    let mut end_opts = false;

    while i < args.len() {
        let a = args[i].as_str();
        if end_opts || !a.starts_with('-') || a == "-" {
            pos.push(a.to_string());
            i += 1;
            continue;
        }
        if a == "--" {
            end_opts = true;
            i += 1;
            continue;
        }
        match a {
            "-h" | "--help" => return Ok(CliAction::PrintAndExit(mast_usage())),
            "-version" | "--version" => {
                return Ok(CliAction::PrintAndExit(format!(
                    "{MEME_COMPAT_VERSION} (fimo-fast {VERSION})\n"
                )));
            }
            "--info" => return Ok(CliAction::PrintAndExit(format_info())),
            "-ev" => {
                let v = next_val(args, &mut i, a)?;
                let f: f64 = v.parse().map_err(|_| format!("invalid -ev '{v}'"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("-ev must be >= 0, got {f}"));
                }
                cfg.ev_thresh = f;
            }
            "-mt" => {
                let v = next_val(args, &mut i, a)?;
                let f: f64 = v.parse().map_err(|_| format!("invalid -mt '{v}'"))?;
                if !f.is_finite() || f < 0.0 || f > 1.0 {
                    return Err(format!("-mt must be in [0, 1], got {f}"));
                }
                cfg.mt_thresh = f;
            }
            "-hit_list" => cfg.hit_list = true,
            "-nostatus" => cfg.nostatus = true,
            "-norc" => cfg.norc = true,
            "-sep" => cfg.sep = true,
            "-comp" => cfg.comp = true,
            "-bfile" => cfg.bfile = Some(next_val(args, &mut i, a)?.to_string()),
            "-m" => cfg.motif_ids.push(next_val(args, &mut i, a)?.to_string()),
            "-mi" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v.parse().map_err(|_| format!("invalid -mi '{v}'"))?;
                if n == 0 {
                    return Err("-mi must be >= 1".into());
                }
                cfg.motif_indices.push(n);
            }
            "-c" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v.parse().map_err(|_| format!("invalid -c '{v}'"))?;
                cfg.count = if n == 0 { None } else { Some(n) };
            }
            "-mev" => {
                let v = next_val(args, &mut i, a)?;
                let f: f64 = v.parse().map_err(|_| format!("invalid -mev '{v}'"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("-mev must be >= 0, got {f}"));
                }
                cfg.mev = Some(f);
            }
            "-best" => cfg.best_only = true,
            "-seqp" => cfg.seqp = true,
            "-w" => cfg.weak = true,
            "-text" => cfg.text = true,
            "-notext" => cfg.notext = true,
            "-nohtml" => cfg.nohtml = true,
            "-remcorr" => cfg.remcorr = true,
            "-minseqs" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v.parse().map_err(|_| format!("invalid -minseqs '{v}'"))?;
                cfg.minseqs = Some(n);
            }
            "-mv" => cfg.mv_name = Some(next_val(args, &mut i, a)?.to_string()),
            "-df" => cfg.df_name = Some(next_val(args, &mut i, a)?.to_string()),
            "-dl" => {
                let _ = next_val(args, &mut i, a)?;
            }
            "-o" => {
                cfg.out_dir = next_val(args, &mut i, a)?.to_string();
                cfg.clobber = false;
            }
            "-oc" => {
                cfg.out_dir = next_val(args, &mut i, a)?.to_string();
                cfg.clobber = true;
            }
            "-t" | "--threads" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v.parse().map_err(|_| format!("invalid {a} '{v}'"))?;
                if n == 0 {
                    return Err(format!("{a} must be >= 1"));
                }
                cfg.threads = n;
            }
            "--device" => {
                let v = next_val(args, &mut i, a)?;
                cfg.device = parse_device(v)?;
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                cfg.device = parse_gpu_flag(v)?;
            }
            "-dna" | "-dblist" | "-diag" => {
                return Err(format!("unsupported MAST option '{a}'"));
            }
            other => {
                if let Some((flag, val)) = other.split_once('=') {
                    match flag {
                        "--threads" => {
                            let n: usize = val
                                .parse()
                                .map_err(|_| format!("invalid --threads '{val}'"))?;
                            if n == 0 {
                                return Err("--threads must be >= 1".into());
                            }
                            cfg.threads = n;
                        }
                        "--device" => cfg.device = parse_device(val)?,
                        "--gpu" => cfg.device = parse_gpu_flag(val)?,
                        _ => return Err(format!("unrecognized mast option '{other}'")),
                    }
                } else {
                    return Err(format!("unrecognized mast option '{other}'"));
                }
            }
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err(format!(
            "mast requires <motif file> <sequence file> (got {} positional args)",
            pos.len()
        ));
    }
    cfg.motif_file = pos[0].clone();
    cfg.seq_file = pos[1].clone();
    Ok(CliAction::Run(ToolConfig::Mast(cfg)))
}
