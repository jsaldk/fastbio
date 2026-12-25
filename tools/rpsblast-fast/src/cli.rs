//! Strict fail-closed CLI parser for `rpsblast`, `rpstblastn`, and `makeprofiledb`
//! with `argv[0]` dispatch, `--program` override, and FastBio `--device`/`--gpu`/`--simd` flags.

use std::path::Path;

use crate::engine::{DeviceMode, ProgramMode, SearchOpts};
use crate::gencode::{is_valid_gencode, Strand};
use crate::makeprofiledb::MakeProfileDbOpts;
use crate::output::parse_outfmt;
use crate::seg::parse_seg_arg;
use crate::simd::{RPS_SIMD_AUTO, RPS_SIMD_AVX2, RPS_SIMD_AVX512, RPS_SIMD_SCALAR};

pub enum CliAction {
    PrintAndExit(String),
    Search {
        opts: SearchOpts,
        simd_mode: i32,
    },
    MakeProfileDb {
        opts: MakeProfileDbOpts,
    },
}

pub fn detect_program_from_argv0(argv0: &str) -> ProgramMode {
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if base.contains("rpstblastn") {
        ProgramMode::RpsTblastn
    } else if base.contains("makeprofiledb") {
        ProgramMode::MakeProfileDb
    } else {
        ProgramMode::RpsBlast
    }
}

pub fn parse_cli(args: &[String]) -> Result<CliAction, String> {
    let argv0 = args.first().map(|s| s.as_str()).unwrap_or("rpsblast-fast");
    let mut program = detect_program_from_argv0(argv0);

    // Pre-scan for --program / -program so program-specific flags validate cleanly
    let mut filtered: Vec<String> = Vec::with_capacity(args.len());
    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--program" || a == "-program" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "missing value after --program".to_string())?;
            program = parse_program_name(val)?;
        } else if let Some(val) = a.strip_prefix("--program=") {
            program = parse_program_name(val)?;
        } else {
            filtered.push(a.clone());
        }
        i += 1;
    }

    match program {
        ProgramMode::MakeProfileDb => parse_makeprofiledb_cli(&filtered),
        ProgramMode::RpsBlast | ProgramMode::RpsTblastn => parse_search_cli(program, &filtered),
    }
}

fn parse_program_name(s: &str) -> Result<ProgramMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "rpsblast" | "rpsblast+" => Ok(ProgramMode::RpsBlast),
        "rpstblastn" => Ok(ProgramMode::RpsTblastn),
        "makeprofiledb" => Ok(ProgramMode::MakeProfileDb),
        _ => Err(format!(
            "invalid --program '{s}' (expected rpsblast, rpstblastn, or makeprofiledb)"
        )),
    }
}

fn parse_bool(s: &str, flag: &str) -> Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "true" | "t" | "1" | "yes" => Ok(true),
        "false" | "f" | "0" | "no" => Ok(false),
        _ => Err(format!("invalid boolean for {flag}: '{s}'")),
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("missing argument after {flag}"))
}

fn parse_search_cli(program: ProgramMode, args: &[String]) -> Result<CliAction, String> {
    let mut opts = SearchOpts {
        program,
        ..Default::default()
    };
    let mut simd_mode = RPS_SIMD_AUTO;
    let is_tblastn = program == ProgramMode::RpsTblastn;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "-help" | "--help" => {
                return Ok(CliAction::PrintAndExit(search_help_text(program)));
            }
            "-version" | "--version" => {
                let name = if is_tblastn { "rpstblastn" } else { "rpsblast" };
                return Ok(CliAction::PrintAndExit(format!(
                    "{name}: 2.9.0+ (rpsblast-fast v{})\n Package: blast 2.9.0, clean-room rpsblast-fast v{}\n",
                    env!("CARGO_PKG_VERSION"),
                    env!("CARGO_PKG_VERSION")
                )));
            }
            "-query" => {
                opts.query_path = next_val(args, &mut i, "-query")?.to_string();
            }
            "-db" => {
                opts.db_prefix = next_val(args, &mut i, "-db")?.to_string();
            }
            "-out" => {
                opts.out_path = next_val(args, &mut i, "-out")?.to_string();
            }
            "-outfmt" => {
                opts.outfmt = next_val(args, &mut i, "-outfmt")?.to_string();
            }
            "-evalue" => {
                let v = next_val(args, &mut i, "-evalue")?;
                opts.evalue = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid -evalue: '{v}'"))?;
                if !opts.evalue.is_finite() || opts.evalue < 0.0 {
                    return Err(format!("invalid -evalue: '{v}' (must be >= 0)"));
                }
            }
            "-max_target_seqs" => {
                let v = next_val(args, &mut i, "-max_target_seqs")?;
                opts.max_target_seqs = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -max_target_seqs: '{v}'"))?;
                if opts.max_target_seqs == 0 {
                    return Err("-max_target_seqs must be >= 1".into());
                }
            }
            "-max_hsps" => {
                let v = next_val(args, &mut i, "-max_hsps")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -max_hsps: '{v}'"))?;
                if n == 0 {
                    return Err("-max_hsps must be >= 1".into());
                }
                opts.max_hsps = Some(n);
            }
            "-qcov_hsp_perc" => {
                let v = next_val(args, &mut i, "-qcov_hsp_perc")?;
                opts.qcov_hsp_perc = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid -qcov_hsp_perc: '{v}'"))?;
                if !(0.0..=100.0).contains(&opts.qcov_hsp_perc) {
                    return Err("-qcov_hsp_perc must be in 0..100".into());
                }
            }
            "-seg" => {
                let v = next_val(args, &mut i, "-seg")?;
                opts.seg = parse_seg_arg(v)?;
            }
            "-soft_masking" => {
                let v = next_val(args, &mut i, "-soft_masking")?;
                opts.soft_masking = parse_bool(v, "-soft_masking")?;
            }
            "-lcase_masking" => {
                opts.lcase_masking = true;
            }
            "-comp_based_stats" => {
                let v = next_val(args, &mut i, "-comp_based_stats")?;
                opts.comp_based_stats = match v.to_ascii_lowercase().as_str() {
                    "0" | "f" | "false" => 0,
                    "1" | "t" | "true" | "d" => 1,
                    _ => {
                        return Err(format!(
                            "invalid -comp_based_stats '{v}' (expected 0/f or 1/t/d)"
                        ));
                    }
                };
            }
            "-num_threads" => {
                let v = next_val(args, &mut i, "-num_threads")?;
                opts.num_threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -num_threads: '{v}'"))?;
                if opts.num_threads == 0 {
                    return Err("-num_threads must be >= 1".into());
                }
            }
            "-window_size" => {
                let v = next_val(args, &mut i, "-window_size")?;
                opts.window_size = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid -window_size: '{v}'"))?;
                if opts.window_size < 0 {
                    return Err("-window_size must be >= 0".into());
                }
            }
            "-xdrop_ungap" => {
                let v = next_val(args, &mut i, "-xdrop_ungap")?;
                opts.xdrop_ungap_bits = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid -xdrop_ungap: '{v}'"))?;
            }
            "-xdrop_gap" => {
                let v = next_val(args, &mut i, "-xdrop_gap")?;
                opts.xdrop_gap_bits = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid -xdrop_gap: '{v}'"))?;
            }
            "-xdrop_gap_final" => {
                let v = next_val(args, &mut i, "-xdrop_gap_final")?;
                opts.xdrop_gap_final_bits = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid -xdrop_gap_final: '{v}'"))?;
            }
            "-ungapped" if is_tblastn => {
                opts.ungapped_only = true;
            }
            "-query_gencode" if is_tblastn => {
                let v = next_val(args, &mut i, "-query_gencode")?;
                let gc = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid -query_gencode: '{v}'"))?;
                if !is_valid_gencode(gc) {
                    return Err(format!(
                        "invalid -query_gencode '{gc}' (valid: 1-6, 9-16, 21-31)"
                    ));
                }
                opts.query_gencode = gc;
            }
            "-strand" if is_tblastn => {
                let v = next_val(args, &mut i, "-strand")?;
                opts.strand = match v.to_ascii_lowercase().as_str() {
                    "both" => Strand::Both,
                    "plus" => Strand::Plus,
                    "minus" => Strand::Minus,
                    _ => return Err(format!("invalid -strand '{v}' (expected both, plus, minus)")),
                };
            }
            "-query_loc" => {
                let v = next_val(args, &mut i, "-query_loc")?;
                let parts: Vec<&str> = v.split('-').collect();
                if parts.len() != 2 {
                    return Err(format!("invalid -query_loc '{v}' (expected start-stop)"));
                }
                let s = parts[0]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -query_loc start: '{v}'"))?;
                let e = parts[1]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -query_loc stop: '{v}'"))?;
                if s == 0 || e < s {
                    return Err(format!("invalid -query_loc range: '{v}'"));
                }
                opts.query_loc = Some((s, e));
            }
            "-parse_deflines" => {
                opts.parse_deflines = true;
            }
            "-show_gis" | "-use_sw_tback" | "-subject_besthit" => {
                // Accepted compatibility flags
            }
            "-dbsize" => {
                let v = next_val(args, &mut i, "-dbsize")?;
                opts.dbsize = Some(
                    v.parse::<u64>()
                        .map_err(|_| format!("invalid -dbsize: '{v}'"))?,
                );
            }
            "-searchsp" => {
                let v = next_val(args, &mut i, "-searchsp")?;
                opts.searchsp = Some(
                    v.parse::<u64>()
                        .map_err(|_| format!("invalid -searchsp: '{v}'"))?,
                );
            }
            "-sum_stats" => {
                let v = next_val(args, &mut i, "-sum_stats")?;
                let _ = parse_bool(v, "-sum_stats")?;
            }
            "-sorthits" => {
                let v = next_val(args, &mut i, "-sorthits")?;
                let n = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid -sorthits: '{v}'"))?;
                if n > 4 {
                    return Err("-sorthits must be 0..4".into());
                }
                opts.sorthits = n;
            }
            "-sorthsps" => {
                let v = next_val(args, &mut i, "-sorthsps")?;
                let n = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid -sorthsps: '{v}'"))?;
                if n > 4 {
                    return Err("-sorthsps must be 0..4".into());
                }
                opts.sorthsps = n;
            }
            "-num_descriptions" => {
                let v = next_val(args, &mut i, "-num_descriptions")?;
                opts.num_descriptions = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -num_descriptions: '{v}'"))?;
            }
            "-num_alignments" => {
                let v = next_val(args, &mut i, "-num_alignments")?;
                opts.num_alignments = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -num_alignments: '{v}'"))?;
            }
            "-line_length" => {
                let v = next_val(args, &mut i, "-line_length")?;
                opts.line_length = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -line_length: '{v}'"))?;
                if opts.line_length == 0 {
                    return Err("-line_length must be >= 1".into());
                }
            }
            "--device" | "-device" => {
                let v = next_val(args, &mut i, "--device")?;
                opts.device = parse_device(v)?;
            }
            "--gpu" | "-gpu" => {
                let v = next_val(args, &mut i, "--gpu")?;
                opts.device = match v {
                    "0" | "false" | "no" => DeviceMode::Cpu,
                    "1" | "true" | "yes" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{v}' (expected 0 or 1)")),
                };
            }
            "--simd" | "-simd" => {
                let v = next_val(args, &mut i, "--simd")?;
                simd_mode = parse_simd(v)?;
            }
            other => {
                if let Some(v) = other.strip_prefix("--device=") {
                    opts.device = parse_device(v)?;
                } else if let Some(v) = other.strip_prefix("--gpu=") {
                    opts.device = match v {
                        "0" | "false" | "no" => DeviceMode::Cpu,
                        "1" | "true" | "yes" => DeviceMode::Gpu,
                        _ => return Err(format!("invalid --gpu '{v}' (expected 0 or 1)")),
                    };
                } else if let Some(v) = other.strip_prefix("--simd=") {
                    simd_mode = parse_simd(v)?;
                } else {
                    return Err(format!("unknown or unsupported argument: '{other}'"));
                }
            }
        }
        i += 1;
    }

    if opts.db_prefix.is_empty() {
        return Err("missing required argument: -db <database_name>".into());
    }
    // Validate outfmt early (fail-closed)
    let _ = parse_outfmt(&opts.outfmt)?;

    Ok(CliAction::Search { opts, simd_mode })
}

fn parse_device(v: &str) -> Result<DeviceMode, String> {
    match v.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        _ => Err(format!("invalid --device '{v}' (expected cpu, gpu, or auto)")),
    }
}

fn parse_simd(v: &str) -> Result<i32, String> {
    match v.to_ascii_lowercase().as_str() {
        "auto" => Ok(RPS_SIMD_AUTO),
        "scalar" => Ok(RPS_SIMD_SCALAR),
        "avx2" => Ok(RPS_SIMD_AVX2),
        "avx512" => Ok(RPS_SIMD_AVX512),
        _ => Err(format!(
            "invalid --simd '{v}' (expected auto, avx512, avx2, or scalar)"
        )),
    }
}

fn parse_makeprofiledb_cli(args: &[String]) -> Result<CliAction, String> {
    let mut opts = MakeProfileDbOpts::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "-help" | "--help" => {
                return Ok(CliAction::PrintAndExit(makeprofiledb_help_text()));
            }
            "-version" | "--version" => {
                return Ok(CliAction::PrintAndExit(
                    format!(
                        "makeprofiledb: 2.9.0+ (rpsblast-fast v{})\n Package: blast 2.9.0, clean-room rpsblast-fast v{}\n",
                        env!("CARGO_PKG_VERSION"),
                        env!("CARGO_PKG_VERSION")
                    ),
                ));
            }
            "-in" => {
                opts.in_list = next_val(args, &mut i, "-in")?.to_string();
            }
            "-out" => {
                opts.out_prefix = Some(next_val(args, &mut i, "-out")?.to_string());
            }
            "-title" => {
                opts.title = Some(next_val(args, &mut i, "-title")?.to_string());
            }
            "-dbtype" => {
                opts.dbtype = next_val(args, &mut i, "-dbtype")?.to_string();
            }
            "-threshold" => {
                let v = next_val(args, &mut i, "-threshold")?;
                opts.threshold = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid -threshold: '{v}'"))?;
            }
            "-scale" => {
                let v = next_val(args, &mut i, "-scale")?;
                opts.scale = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid -scale: '{v}'"))?;
                if opts.scale <= 0.0 {
                    return Err("-scale must be > 0".into());
                }
            }
            "-gapopen" => {
                let v = next_val(args, &mut i, "-gapopen")?;
                opts.gap_open = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("invalid -gapopen: '{v}'"))?,
                );
            }
            "-gapextend" => {
                let v = next_val(args, &mut i, "-gapextend")?;
                opts.gap_extend = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("invalid -gapextend: '{v}'"))?,
                );
            }
            "-matrix" => {
                let v = next_val(args, &mut i, "-matrix")?.to_ascii_uppercase();
                match v.as_str() {
                    "BLOSUM45" | "BLOSUM50" | "BLOSUM62" | "BLOSUM80" | "BLOSUM90" | "PAM30"
                    | "PAM70" | "PAM250" => opts.matrix = v,
                    _ => return Err(format!("unsupported -matrix '{v}'")),
                }
            }
            "-index" => {
                let v = next_val(args, &mut i, "-index")?;
                opts.index = parse_bool(v, "-index")?;
            }
            "-num_threads" => {
                let v = next_val(args, &mut i, "-num_threads")?;
                opts.num_threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -num_threads: '{v}'"))?
                    .max(1);
            }
            "-max_file_sz" | "-obsr_threshold" | "-exclude_invalid" | "-logfile" => {
                let _ = next_val(args, &mut i, a)?;
            }
            "-binary" => {
                return Err("binary scoremat (-binary) is not supported; provide ASN.1 text .smp or ASCII .pssm".into());
            }
            other => {
                return Err(format!("unknown or unsupported makeprofiledb argument: '{other}'"));
            }
        }
        i += 1;
    }

    if opts.in_list.is_empty() {
        return Err("missing required argument: -in <in_pssm_list>".into());
    }
    Ok(CliAction::MakeProfileDb { opts })
}

fn search_help_text(prog: ProgramMode) -> String {
    let is_t = prog == ProgramMode::RpsTblastn;
    let name = if is_t { "rpstblastn" } else { "rpsblast" };
    let extra = if is_t {
        "  -query_gencode <int>     Genetic code (1-6, 9-16, 21-31; default: 1)\n\
         -strand <both|plus|minus> Query strand(s) to translate (default: both)\n\
         -ungapped                Perform ungapped alignment only\n"
    } else {
        ""
    };
    format!(
        "USAGE\n  {name} -db <database_name> [-query <file>] [-out <file>] [options]\n\n\
         DESCRIPTION\n  Clean-room SIMD + dual-CUDA accelerated {name} (NCBI BLAST+ 2.9.0 compatible)\n\n\
         OPTIONS\n\
         -query <file>            Input FASTA (plain, .gz, or '-' for stdin)\n\
         -db <prefix>             NCBI RPS database prefix (.pin/.phr/.psq/.rps/.aux)\n\
         -out <file>              Output file (default: stdout '-')\n\
         -outfmt <spec>           0 (pairwise), 6 [cols], 7 [cols], 10 [cols]\n\
         -evalue <real>           Expectation value threshold (default: 10)\n\
         -max_target_seqs <int>   Max aligned profile targets per query (default: 500)\n\
         -max_hsps <int>          Max HSPs per target profile\n\
         -seg <yes|no|W L H>      SEG low-complexity filter (default: no)\n\
         -comp_based_stats <0|1>  Composition-based statistics (default: 1)\n\
         -num_threads <int>       CPU worker threads (default: 1)\n\
         {extra}\
         --device <cpu|gpu|auto>  Execution device (default: cpu; zero CUDA dlopen)\n\
         --gpu <0|1>              Shortcut for --device cpu / gpu\n\
         --simd <auto|avx512|avx2|scalar>  CPU SIMD backend override\n\
         -version                 Print version and exit\n"
    )
}

fn makeprofiledb_help_text() -> String {
    "USAGE\n  makeprofiledb -in <list.pn> [-out <prefix>] [options]\n\n\
     DESCRIPTION\n  Clean-room stock-compatible RPS profile database builder (NCBI BLAST+ 2.9.0 compatible)\n\n\
     OPTIONS\n\
     -in <list.pn>            Whitespace-delimited list of .smp or ASCII .pssm files\n\
     -out <prefix>            Output database prefix (default: -in path)\n\
     -dbtype <rps|delta|cobalt> Database type (default: rps)\n\
     -title <string>          Database title\n\
     -threshold <real>        3-mer neighborhood word threshold (default: 9.82)\n\
     -scale <real>            PSSM scale factor if computing from freqRatios (default: 100)\n\
     -gapopen <int>           Gap opening penalty\n\
     -gapextend <int>         Gap extension penalty\n\
     -matrix <name>           Matrix (BLOSUM45/50/62/80/90, PAM30/70/250; default: BLOSUM62)\n\
     -index <true|false>      Write .loo lookup index (default: true)\n\
     -num_threads <int>       Parallel PSSM parser threads (default: 1)\n\
     -version                 Print version and exit\n"
        .to_string()
}
