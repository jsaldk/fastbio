use crate::trimmers::Trimmer;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub enum Mode {
    Se {
        input: String,
        output: String,
    },
    Pe {
        in1: String,
        in2: String,
        out1p: String,
        out1u: String,
        out2p: String,
        out2u: String,
    },
}

#[derive(Clone, Debug)]
pub struct Config {
    pub mode: Mode,
    pub threads: usize,
    pub phred_offset: i32, // 0 = auto, 33, or 64
    pub trimlog: Option<String>,
    pub trimmers: Vec<Trimmer>,
}

pub fn print_usage() {
    eprintln!("Usage: ");
    eprintln!("       PE [-threads <threads>] [-phred33|-phred64] [-trimlog <trimLogFile>] [-basein <inputBase> | <inputFile1> <inputFile2>] [-baseout <outputBase> | <outputFile1P> <outputFile1U> <outputFile2P> <outputFile2U>] <trimmer1>...");
    eprintln!("   or: ");
    eprintln!("       SE [-threads <threads>] [-phred33|-phred64] [-trimlog <trimLogFile>] <inputFile> <outputFile> <trimmer1>...");
}

fn calc_auto_threads() -> usize {
    let n = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    n.min(16)
}

fn get_file_extension_index(name: &str) -> usize {
    const EXTS: &[&str] = &[".fq", ".fastq", ".txt", ".gz", ".bz2", ".zip"];
    let mut cur = name;
    let mut done = false;
    while !done {
        done = true;
        for ext in EXTS {
            if let Some(stripped) = cur.strip_suffix(ext) {
                cur = stripped;
                done = false;
            }
        }
    }
    cur.len()
}

fn replace_last(s: &str, pat: &str, rep: &str) -> Option<String> {
    let idx = s.rfind(pat)?;
    let mut out = String::with_capacity(s.len() - pat.len() + rep.len());
    out.push_str(&s[..idx]);
    out.push_str(rep);
    out.push_str(&s[idx + pat.len()..]);
    Some(out)
}

fn join_parent(parent: Option<&Path>, name: String) -> String {
    match parent {
        Some(p) if !p.as_os_str().is_empty() => {
            let mut pb = PathBuf::from(p);
            pb.push(name);
            pb.to_string_lossy().into_owned()
        }
        _ => name,
    }
}

fn calculate_templated_input(base: &str) -> Option<(String, String)> {
    const PATS: &[(&str, &str)] = &[
        ("_R1_", "_R2_"),
        ("_f", "_r"),
        (".f", ".r"),
        ("_1", "_2"),
        (".1", ".2"),
    ];
    let p = Path::new(base);
    let parent = p.parent();
    let fname = p.file_name()?.to_str()?;
    let ext_idx = get_file_extension_index(fname);
    let stem = &fname[..ext_idx];
    let ext = &fname[ext_idx..];

    for &(p1, p2) in PATS {
        if let Some(replaced) = replace_last(stem, p1, p2) {
            let in2 = join_parent(parent, format!("{}{}", replaced, ext));
            return Some((base.to_string(), in2));
        }
    }
    None
}

fn calculate_templated_output(base: &str) -> Option<(String, String, String, String)> {
    let p = Path::new(base);
    let parent = p.parent();
    let fname = p.file_name()?.to_str()?;
    let ext_idx = get_file_extension_index(fname);
    let stem = &fname[..ext_idx];
    let ext = &fname[ext_idx..];

    Some((
        join_parent(parent, format!("{}_1P{}", stem, ext)),
        join_parent(parent, format!("{}_1U{}", stem, ext)),
        join_parent(parent, format!("{}_2P{}", stem, ext)),
        join_parent(parent, format!("{}_2U{}", stem, ext)),
    ))
}

pub enum CliAction {
    Run(Box<Config>),
    ExitOk,
    UsageError,
}

pub fn parse_args(args: &[String]) -> io::Result<CliAction> {
    if args.is_empty() {
        return Ok(CliAction::UsageError);
    }

    match args[0].as_str() {
        "-version" | "--version" => {
            println!(
                "trimmomatic-fast {} (Trimmomatic 0.32 compatible; SIMD: {})",
                env!("CARGO_PKG_VERSION"),
                crate::simd::simd_name()
            );
            Ok(CliAction::ExitOk)
        }
        "-h" | "--help" => {
            print_usage();
            Ok(CliAction::ExitOk)
        }
        "SE" => parse_se(&args[1..]),
        "PE" => parse_pe(&args[1..]),
        _ => Ok(CliAction::UsageError),
    }
}

fn parse_se(args: &[String]) -> io::Result<CliAction> {
    let mut i = 0usize;
    let mut phred_offset = 0i32;
    let mut threads = 0usize;
    let mut trimlog: Option<String> = None;
    let mut bad_option = false;

    while i < args.len() && args[i].starts_with('-') {
        let opt = args[i].as_str();
        i += 1;
        match opt {
            "-phred33" => phred_offset = 33,
            "-phred64" => phred_offset = 64,
            "-threads" => {
                if i < args.len() {
                    threads = args[i].parse::<usize>().map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("Invalid -threads value: {}", args[i]),
                        )
                    })?;
                    i += 1;
                } else {
                    bad_option = true;
                }
            }
            "-trimlog" => {
                if i < args.len() {
                    trimlog = Some(args[i].clone());
                    i += 1;
                } else {
                    bad_option = true;
                }
            }
            _ => {
                eprintln!("Unknown option {}", opt);
                bad_option = true;
            }
        }
    }

    if bad_option || args.len().saturating_sub(i) < 3 {
        return Ok(CliAction::UsageError);
    }

    eprint!("TrimmomaticSE: Started with arguments:");
    for a in args {
        eprint!(" {}", a);
    }
    eprintln!();

    if threads == 0 {
        threads = calc_auto_threads();
        eprintln!("Automatically using {} threads", threads);
    }

    let input = args[i].clone();
    i += 1;
    let output = args[i].clone();
    i += 1;

    let mut trimmers = Vec::with_capacity(args.len() - i);
    for spec in &args[i..] {
        trimmers.push(Trimmer::parse(spec)?);
    }

    Ok(CliAction::Run(Box::new(Config {
        mode: Mode::Se { input, output },
        threads,
        phred_offset,
        trimlog,
        trimmers,
    })))
}

fn parse_pe(args: &[String]) -> io::Result<CliAction> {
    let mut i = 0usize;
    let mut phred_offset = 0i32;
    let mut threads = 0usize;
    let mut basein: Option<String> = None;
    let mut baseout: Option<String> = None;
    let mut trimlog: Option<String> = None;
    let mut bad_option = false;

    while i < args.len() && args[i].starts_with('-') {
        let opt = args[i].as_str();
        i += 1;
        match opt {
            "-phred33" => phred_offset = 33,
            "-phred64" => phred_offset = 64,
            "-threads" => {
                if i < args.len() {
                    threads = args[i].parse::<usize>().map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("Invalid -threads value: {}", args[i]),
                        )
                    })?;
                    i += 1;
                } else {
                    bad_option = true;
                }
            }
            "-trimlog" => {
                if i < args.len() {
                    trimlog = Some(args[i].clone());
                    i += 1;
                } else {
                    bad_option = true;
                }
            }
            "-basein" => {
                if i < args.len() {
                    basein = Some(args[i].clone());
                    i += 1;
                } else {
                    bad_option = true;
                }
            }
            "-baseout" => {
                if i < args.len() {
                    baseout = Some(args[i].clone());
                    i += 1;
                } else {
                    bad_option = true;
                }
            }
            _ => {
                eprintln!("Unknown option {}", opt);
                bad_option = true;
            }
        }
    }

    let min_pos = 1
        + if basein.is_none() { 2 } else { 0 }
        + if baseout.is_none() { 4 } else { 0 };

    if bad_option || args.len().saturating_sub(i) < min_pos {
        return Ok(CliAction::UsageError);
    }

    eprint!("TrimmomaticPE: Started with arguments:");
    for a in args {
        eprint!(" {}", a);
    }
    eprintln!();

    if threads == 0 {
        threads = calc_auto_threads();
        if threads > 1 {
            eprintln!("Multiple cores found: Using {} threads", threads);
        }
    }

    let (in1, in2) = if let Some(ref bi) = basein {
        let Some((f1, f2)) = calculate_templated_input(bi) else {
            eprintln!("Unable to determine input files from: {}", bi);
            std::process::exit(1);
        };
        println!("Using templated Input files: {} {}", f1, f2);
        (f1, f2)
    } else {
        let f1 = args[i].clone();
        let f2 = args[i + 1].clone();
        i += 2;
        (f1, f2)
    };

    let (out1p, out1u, out2p, out2u) = if let Some(ref bo) = baseout {
        let Some((o1p, o1u, o2p, o2u)) = calculate_templated_output(bo) else {
            eprintln!("Unable to determine output files from: {}", bo);
            std::process::exit(1);
        };
        println!("Using templated Output files: {} {} {} {}", o1p, o1u, o2p, o2u);
        (o1p, o1u, o2p, o2u)
    } else {
        let o1p = args[i].clone();
        let o1u = args[i + 1].clone();
        let o2p = args[i + 2].clone();
        let o2u = args[i + 3].clone();
        i += 4;
        (o1p, o1u, o2p, o2u)
    };

    let mut trimmers = Vec::with_capacity(args.len() - i);
    for spec in &args[i..] {
        trimmers.push(Trimmer::parse(spec)?);
    }

    Ok(CliAction::Run(Box::new(Config {
        mode: Mode::Pe {
            in1,
            in2,
            out1p,
            out1u,
            out2p,
            out2u,
        },
        threads,
        phred_offset,
        trimlog,
        trimmers,
    })))
}
