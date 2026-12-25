//! `makeblastdb-fast` v0.2.0 — Clean-room MIT drop-in acceleration of NCBI BLAST+
//! `makeblastdb` and `blastdbcmd` (std-only Rust + C11 SIMD + optional dual CUDA 13/12).

mod asn1;
mod blastdb;
mod gpu;
mod gzip;
mod isam;
mod mmap;
mod simd;

use blastdb::{BlastDbCmdOpts, DbType, DeviceMode, MakeBlastDbOpts, Strand};
use std::env;
use std::path::Path;
use std::process;

const VERSION_STR: &str = "0.2.0";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Program {
    MakeBlastDb,
    BlastDbCmd,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4)
}

fn parse_device(s: &str) -> Result<DeviceMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        _ => Err(format!("invalid --device '{s}' (expected cpu|gpu|auto)")),
    }
}

fn parse_dbtype(s: &str) -> Result<DbType, String> {
    match s {
        "prot" => Ok(DbType::Prot),
        "nucl" => Ok(DbType::Nucl),
        _ => Err(format!("invalid -dbtype '{s}' (expected prot|nucl)")),
    }
}

fn print_makeblastdb_help() {
    println!(
        "makeblastdb-fast {VERSION_STR} (drop-in replacement for NCBI BLAST+ makeblastdb)\n\
USAGE:\n  makeblastdb -in <fasta[.gz]> -dbtype <prot|nucl> [options]\n\n\
OPTIONS:\n  \
  -in <file>               Input FASTA (supports .gz or '-' for stdin)\n  \
  -input_type <type>       Input format (fasta; default: fasta)\n  \
  -dbtype <prot|nucl>      Molecule type (required)\n  \
  -out <prefix>            Output database prefix (default: input path)\n  \
  -title <str>             Database title (default: input path)\n  \
  -parse_seqids            Build accession/seqid ISAM index (.psi/.psd or .nsi/.nsd)\n  \
  -hash_index              Build sequence hash index (.phi/.phd or .nhi/.nhd)\n  \
  -blastdb_version <4|5>   BLASTDB format version (default: 4)\n  \
  -max_file_sz <size>      Max volume size string (default: 1GB)\n  \
  -taxid <int>             Taxonomy ID for all sequences (default: 0)\n  \
  -logfile <file>          Redirect log output to file\n  \
  -t, --threads <N>        Worker thread count (default: min(cores, 16))\n  \
  --device <cpu|gpu|auto>  Compute backend (default: cpu; 0 CUDA libs opened)\n  \
  --gpu <0|1>              Shorthand for --device cpu / --device gpu\n  \
  --simd <auto|avx512|avx2|scalar>  Override C11 SIMD dispatch\n  \
  --date <str>             Pin deterministic BLASTDB date string\n  \
  -h, -help, --help        Show this help\n  \
  -version, --version      Show version"
    );
}

fn print_blastdbcmd_help() {
    println!(
        "makeblastdb-fast {VERSION_STR} (drop-in replacement for NCBI BLAST+ blastdbcmd)\n\
USAGE:\n  blastdbcmd -db <prefix> [-info | -entry <id> | -entry_batch <file>] [options]\n\n\
OPTIONS:\n  \
  -db <prefix>             BLAST database path (default: nr)\n  \
  -dbtype <guess|prot|nucl> Molecule type (default: guess)\n  \
  -info                    Print database summary information\n  \
  -entry <all|id,...>      Retrieve 'all' or comma-delimited sequence identifiers\n  \
  -entry_batch <file>      Retrieve sequence IDs listed one per line (optional range/strand)\n  \
  -range <start-stop>      1-based inclusive subsequence range\n  \
  -strand <plus|minus>     Strand for nucleotide retrieval (default: plus)\n  \
  -outfmt <fmt>            Output format (default: %f; supports %f %a %i %t %l %s %T %o %g %%)\n  \
  -line_length <N>         FASTA sequence wrap width (default: 80)\n  \
  -long_seqids             Use full bar-delimited Seq-id in FASTA deflines\n  \
  -ctrl_a                  Use Ctrl-A separator for redundant deflines\n  \
  -target_only             Restrict defline to target entry\n  \
  -out <file>              Output file (default: stdout)\n  \
  -logfile <file>          Log file path\n  \
  -t, --threads <N>        Worker thread count (default: min(cores, 16))\n  \
  --device <cpu|gpu|auto>  Compute backend (default: cpu; 0 CUDA libs opened)\n  \
  --gpu <0|1>              Shorthand for --device cpu / --device gpu\n  \
  --simd <auto|avx512|avx2|scalar>  Override C11 SIMD dispatch\n  \
  -h, -help, --help        Show this help\n  \
  -version, --version      Show version"
    );
}

fn detect_program(argv0: &str, args: &[String]) -> Result<(Program, Vec<String>), String> {
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("makeblastdb");
    let mut prog = if base.contains("blastdbcmd") {
        Program::BlastDbCmd
    } else {
        Program::MakeBlastDb
    };
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--program" {
            if i + 1 >= args.len() {
                return Err("missing value after --program".into());
            }
            prog = match args[i + 1].as_str() {
                "makeblastdb" => Program::MakeBlastDb,
                "blastdbcmd" => Program::BlastDbCmd,
                other => {
                    return Err(format!(
                        "invalid --program '{other}' (expected makeblastdb|blastdbcmd)"
                    ));
                }
            };
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--program=") {
            prog = match val {
                "makeblastdb" => Program::MakeBlastDb,
                "blastdbcmd" => Program::BlastDbCmd,
                other => {
                    return Err(format!(
                        "invalid --program '{other}' (expected makeblastdb|blastdbcmd)"
                    ));
                }
            };
            i += 1;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    Ok((prog, rest))
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing argument after {flag}"));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

fn run_makeblastdb_cli(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut input_type = String::from("fasta");
    let mut dbtype: Option<DbType> = None;
    let mut out: Option<String> = None;
    let mut title: Option<String> = None;
    let mut parse_seqids = false;
    let mut hash_index = false;
    let mut blastdb_version = 4u32;
    let mut max_file_sz = String::from("1GB");
    let mut taxid = 0i32;
    let mut logfile: Option<String> = None;
    let mut threads = default_threads();
    let mut device = DeviceMode::Cpu;
    let mut simd_mode = simd::SIMD_AUTO;
    let mut date_override: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "-help" | "--help" => {
                print_makeblastdb_help();
                return Ok(());
            }
            "-version" | "--version" => {
                println!("makeblastdb: 2.9.0+ (makeblastdb-fast {VERSION_STR})");
                return Ok(());
            }
            "-in" => input = Some(next_arg(args, &mut i, "-in")?.to_string()),
            "-input_type" => input_type = next_arg(args, &mut i, "-input_type")?.to_string(),
            "-dbtype" => dbtype = Some(parse_dbtype(next_arg(args, &mut i, "-dbtype")?)?),
            "-out" => out = Some(next_arg(args, &mut i, "-out")?.to_string()),
            "-title" => title = Some(next_arg(args, &mut i, "-title")?.to_string()),
            "-parse_seqids" => parse_seqids = true,
            "-hash_index" => hash_index = true,
            "-blastdb_version" => {
                let s = next_arg(args, &mut i, "-blastdb_version")?;
                blastdb_version = s
                    .parse::<u32>()
                    .map_err(|_| format!("invalid -blastdb_version '{s}'"))?;
            }
            "-max_file_sz" => max_file_sz = next_arg(args, &mut i, "-max_file_sz")?.to_string(),
            "-taxid" => {
                let s = next_arg(args, &mut i, "-taxid")?;
                taxid = s
                    .parse::<i32>()
                    .map_err(|_| format!("invalid -taxid '{s}'"))?;
                if taxid < 0 {
                    return Err(format!("-taxid must be >= 0 (got {taxid})"));
                }
            }
            "-logfile" => logfile = Some(next_arg(args, &mut i, "-logfile")?.to_string()),
            "-t" | "--threads" => {
                let s = next_arg(args, &mut i, a)?;
                threads = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{s}'"))?;
                if threads == 0 {
                    return Err("thread count must be >= 1".into());
                }
            }
            "--device" => device = parse_device(next_arg(args, &mut i, "--device")?)?,
            "--gpu" => {
                let s = next_arg(args, &mut i, "--gpu")?;
                device = match s {
                    "0" => DeviceMode::Cpu,
                    "1" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{s}' (expected 0|1)")),
                };
            }
            "--simd" => simd_mode = simd::parse_simd_mode(next_arg(args, &mut i, "--simd")?)?,
            "--date" => date_override = Some(next_arg(args, &mut i, "--date")?.to_string()),
            _ => {
                return Err(format!("unknown argument for makeblastdb: '{a}'"));
            }
        }
        i += 1;
    }

    let dbtype = dbtype.ok_or_else(|| "missing mandatory argument: -dbtype <prot|nucl>".to_string())?;
    let input = input.unwrap_or_else(|| "-".to_string());
    let out = match out {
        Some(o) => o,
        None => {
            if input == "-" {
                return Err("missing mandatory argument: -out when reading from stdin".into());
            }
            input.clone()
        }
    };

    let opts = MakeBlastDbOpts {
        input,
        input_type,
        dbtype,
        out,
        title,
        parse_seqids,
        hash_index,
        blastdb_version,
        max_file_sz,
        taxid,
        logfile,
        threads,
        device,
        simd_mode,
        date_override,
    };
    blastdb::run_makeblastdb(&opts)
}

fn run_blastdbcmd_cli(args: &[String]) -> Result<(), String> {
    let mut db = String::from("nr");
    let mut db_set = false;
    let mut dbtype: Option<DbType> = None;
    let mut info = false;
    let mut entry: Option<String> = None;
    let mut entry_batch: Option<String> = None;
    let mut range: Option<(usize, usize)> = None;
    let mut strand = Strand::Plus;
    let mut outfmt = String::from("%f");
    let mut line_length = 80usize;
    let mut long_seqids = false;
    let mut ctrl_a = false;
    let mut out: Option<String> = None;
    let mut threads = default_threads();
    let mut device = DeviceMode::Cpu;
    let mut simd_mode = simd::SIMD_AUTO;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "-help" | "--help" => {
                print_blastdbcmd_help();
                return Ok(());
            }
            "-version" | "--version" => {
                println!("blastdbcmd: 2.9.0+ (makeblastdb-fast {VERSION_STR})");
                return Ok(());
            }
            "-db" => {
                db = next_arg(args, &mut i, "-db")?.to_string();
                db_set = true;
            }
            "-dbtype" => {
                let s = next_arg(args, &mut i, "-dbtype")?;
                dbtype = match s {
                    "guess" => None,
                    "prot" => Some(DbType::Prot),
                    "nucl" => Some(DbType::Nucl),
                    _ => return Err(format!("invalid -dbtype '{s}' (expected guess|prot|nucl)")),
                };
            }
            "-info" => info = true,
            "-entry" => entry = Some(next_arg(args, &mut i, "-entry")?.to_string()),
            "-entry_batch" => entry_batch = Some(next_arg(args, &mut i, "-entry_batch")?.to_string()),
            "-range" => range = Some(blastdb::parse_range_arg(next_arg(args, &mut i, "-range")?)?),
            "-strand" => strand = blastdb::parse_strand_arg(next_arg(args, &mut i, "-strand")?)?,
            "-outfmt" => outfmt = next_arg(args, &mut i, "-outfmt")?.to_string(),
            "-line_length" => {
                let s = next_arg(args, &mut i, "-line_length")?;
                line_length = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -line_length '{s}'"))?;
                if line_length == 0 {
                    return Err("-line_length must be >= 1".into());
                }
            }
            "-long_seqids" => long_seqids = true,
            "-target_only" => {}
            "-ctrl_a" => ctrl_a = true,
            "-exact_length" => {}
            "-out" => out = Some(next_arg(args, &mut i, "-out")?.to_string()),
            "-logfile" => { let _ = next_arg(args, &mut i, "-logfile")?; }
            "-t" | "--threads" => {
                let s = next_arg(args, &mut i, a)?;
                threads = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{s}'"))?;
                if threads == 0 {
                    return Err("thread count must be >= 1".into());
                }
            }
            "--device" => device = parse_device(next_arg(args, &mut i, "--device")?)?,
            "--gpu" => {
                let s = next_arg(args, &mut i, "--gpu")?;
                device = match s {
                    "0" => DeviceMode::Cpu,
                    "1" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{s}' (expected 0|1)")),
                };
            }
            "--simd" => simd_mode = simd::parse_simd_mode(next_arg(args, &mut i, "--simd")?)?,
            _ => {
                return Err(format!("unknown argument for blastdbcmd: '{a}'"));
            }
        }
        i += 1;
    }

    if !db_set && !info && entry.is_none() && entry_batch.is_none() {
        return Err("blastdbcmd requires -db and one of -info, -entry, or -entry_batch".into());
    }
    if info && (entry.is_some() || entry_batch.is_some()) {
        return Err("-info is incompatible with -entry / -entry_batch".into());
    }
    if entry.is_some() && entry_batch.is_some() {
        return Err("-entry is incompatible with -entry_batch".into());
    }

    let opts = BlastDbCmdOpts {
        db,
        dbtype,
        info,
        entry,
        entry_batch,
        range,
        strand,
        outfmt,
        line_length,
        long_seqids,
        ctrl_a,
        out,
        threads,
        device,
        simd_mode,
    };
    blastdb::run_blastdbcmd(&opts)
}

fn main() {
    let raw_args: Vec<String> = env::args().collect();
    let argv0 = raw_args.first().map(|s| s.as_str()).unwrap_or("makeblastdb");
    let rest = if raw_args.len() > 1 { &raw_args[1..] } else { &[] };

    let (prog, args) = match detect_program(argv0, rest) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    };

    if args.is_empty() {
        match prog {
            Program::MakeBlastDb => {
                eprintln!("Error: missing mandatory arguments (-in, -dbtype)");
                process::exit(1);
            }
            Program::BlastDbCmd => {
                eprintln!("Error: missing mandatory arguments (-db, -info/-entry/-entry_batch)");
                process::exit(1);
            }
        }
    }

    let res = match prog {
        Program::MakeBlastDb => run_makeblastdb_cli(&args),
        Program::BlastDbCmd => run_blastdbcmd_cli(&args),
    };
    if let Err(e) = res {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}
