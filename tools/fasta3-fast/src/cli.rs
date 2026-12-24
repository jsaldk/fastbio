//! Drop-in FASTA3 (`ssearch` / `ssearch34` / `fasta3` / `fasta34`) CLI parser.

use std::path::Path;

use crate::matrix::{ScoringMatrix, SeqKind};
use crate::simd::SimdMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Program {
    Ssearch,
    Fasta,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Classic,    // -m 0
    BlastTab,   // -m 8
    BlastTabC,  // -m 8C
    SummaryTab, // -m 9
    Machine10,  // -m 10
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrandMode {
    Both,
    ForwardOnly,
    ReverseOnly,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub program: Program,
    pub invoked_as: String,
    pub argv_line: String,
    pub query_path: String,
    pub library_path: String,
    pub out_path: Option<String>,
    pub matrix: ScoringMatrix,
    pub gap_first: i32,
    pub gap_ext: i32,
    pub evalue_cutoff: f64,
    pub max_scores: usize,
    pub max_alns: usize,
    pub threads: usize,
    pub is_dna: bool,
    pub strand: StrandMode,
    pub ktup: usize,
    pub out_fmt: OutputFormat,
    pub stats_mode: i32,
    pub line_width: usize,
    pub quiet: bool,
    pub device: DeviceMode,
    pub gpu_id: i32,
    pub simd: SimdMode,
}

pub enum CliAction {
    Help(String),
    Version(String),
    Run(Config),
}

fn detect_program_from_argv0(argv0: &str) -> Program {
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(argv0)
        .to_ascii_lowercase();
    if base.starts_with("ssearch") {
        Program::Ssearch
    } else if base.starts_with("fasta") {
        Program::Fasta
    } else {
        Program::Ssearch
    }
}

fn usage_text() -> String {
    concat!(
        "fasta3-fast v0.1.0 - Clean-room SIMD + dual CUDA 13/12 drop-in for FASTA3 (ssearch / fasta)\n",
        "\n",
        "Usage:\n",
        "  ssearch34 [options] <query.fa> <library.fa>\n",
        "  fasta34   [options] <query.fa> <library.fa> [ktup]\n",
        "  fasta3-fast [--program ssearch|fasta] [options] <query.fa> <library.fa> [ktup]\n",
        "\n",
        "FASTA3 Options:\n",
        "  -Q, -q            Quiet / non-interactive mode\n",
        "  -m <fmt>          Output format: 0 (classic), 8 (BLAST tabular), 8C (commented tabular),\n",
        "                    9 (classic + alignment summary columns), 10 (machine-parseable)\n",
        "  -s <matrix>       Scoring matrix: BL50 (default), BL62, BP62, PAM250, PAM120, BL80, DNA, or file\n",
        "  -f <int>          Gap open (first residue) penalty (accepts positive or negative, e.g. -12 or 12)\n",
        "  -g <int>          Gap extension penalty (accepts positive or negative, e.g. -2 or 2)\n",
        "  -E <float>        Expectation value (E-value) cutoff (default: 10.0 protein, 2.0 DNA)\n",
        "  -b <int>          Maximum number of scores to display (default: 50)\n",
        "  -d <int>          Maximum number of alignments to display (default: 20)\n",
        "  -T <int>          Number of CPU worker threads (default: 1)\n",
        "  -n                DNA / nucleotide query and library (+5/-4, -16/-4, both strands)\n",
        "  -3                Forward strand only (DNA mode)\n",
        "  -i                Reverse-complement strand only (DNA mode)\n",
        "  -O <file>         Write output to file instead of stdout\n",
        "  -z <int>          Statistics mode: 1 (Pearson length-regressed z-score, default), 0 (Altschul-Gish)\n",
        "  -H                Omit histogram (accepted for compatibility)\n",
        "  -w <int>          Alignment display width (default: 60)\n",
        "\n",
        "FastBio Extensions:\n",
        "  --program <mode>  Override argv[0] dispatch: ssearch | fasta\n",
        "  --device <dev>    Execution device: cpu (default) | gpu | auto\n",
        "  --gpu <0|1>       Shorthand for --device cpu (0) or --device gpu (1)\n",
        "  --gpu-id <int>    CUDA device index (default: 0)\n",
        "  --simd <isa>      CPU SIMD ISA: auto (default) | avx512 | avx2 | scalar\n",
        "  -h, --help        Show this help message\n",
        "  -V, --version     Show version\n",
    )
    .to_string()
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("option '{flag}' requires an argument"));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    let argv0 = args.first().map(|s| s.as_str()).unwrap_or("fasta3-fast");
    let mut program = detect_program_from_argv0(argv0);
    let mut matrix_name: Option<String> = None;
    let mut gap_first_opt: Option<i32> = None;
    let mut gap_ext_opt: Option<i32> = None;
    let mut evalue_opt: Option<f64> = None;
    let mut max_scores_opt: Option<usize> = None;
    let mut max_alns_opt: Option<usize> = None;
    let mut threads: usize = 1;
    let mut is_dna = false;
    let mut strand = StrandMode::Both;
    let mut out_path: Option<String> = None;
    let mut out_fmt = OutputFormat::Classic;
    let mut stats_mode: i32 = 1;
    let mut line_width: usize = 60;
    let mut quiet = false;
    let mut device = DeviceMode::Cpu;
    let mut gpu_id: i32 = 0;
    let mut simd = SimdMode::Auto;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 1usize;
    let mut end_of_opts = false;
    while i < args.len() {
        let a = args[i].as_str();
        if end_of_opts || !a.starts_with('-') || a == "-" {
            positionals.push(a.to_string());
            i += 1;
            continue;
        }
        if a == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        match a {
            "-h" | "--help" => return Ok(CliAction::Help(usage_text())),
            "-V" | "--version" => {
                return Ok(CliAction::Version(
                    "fasta3-fast 0.1.0 (clean-room FASTA3 ssearch/fasta compatible)".to_string(),
                ));
            }
            "-Q" | "-q" => quiet = true,
            "-H" => {}
            "-n" | "-p" => {
                if a == "-n" {
                    is_dna = true;
                } else {
                    is_dna = false;
                }
            }
            "-3" => strand = StrandMode::ForwardOnly,
            "-i" => strand = StrandMode::ReverseOnly,
            "--program" => {
                let v = next_val(args, &mut i, a)?;
                program = match v.to_ascii_lowercase().as_str() {
                    "ssearch" | "ssearch34" | "ssearch36" => Program::Ssearch,
                    "fasta" | "fasta3" | "fasta34" | "fasta36" => Program::Fasta,
                    _ => return Err(format!("invalid --program '{v}' (expected ssearch or fasta)")),
                };
            }
            "--device" => {
                let v = next_val(args, &mut i, a)?;
                device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{v}' (expected cpu, gpu, or auto)")),
                };
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                device = match v {
                    "0" | "false" | "off" => DeviceMode::Cpu,
                    "1" | "true" | "on" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{v}' (expected 0 or 1)")),
                };
            }
            "--gpu-id" => {
                let v = next_val(args, &mut i, a)?;
                gpu_id = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --gpu-id '{v}'"))?;
                if gpu_id < 0 {
                    return Err("--gpu-id must be >= 0".into());
                }
            }
            "--simd" => {
                let v = next_val(args, &mut i, a)?;
                simd = match v.to_ascii_lowercase().as_str() {
                    "auto" => SimdMode::Auto,
                    "avx512" | "avx-512" => SimdMode::Avx512,
                    "avx2" => SimdMode::Avx2,
                    "scalar" => SimdMode::Scalar,
                    _ => {
                        return Err(format!(
                            "invalid --simd '{v}' (expected auto, avx512, avx2, or scalar)"
                        ));
                    }
                };
            }
            "-s" => {
                matrix_name = Some(next_val(args, &mut i, a)?.to_string());
            }
            "-f" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid gap open penalty '-f {v}'"))?;
                gap_first_opt = Some(n.abs());
            }
            "-g" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid gap ext penalty '-g {v}'"))?;
                gap_ext_opt = Some(n.abs());
            }
            "-E" => {
                let v = next_val(args, &mut i, a)?;
                let e = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid E-value cutoff '-E {v}'"))?;
                if !e.is_finite() || e < 0.0 {
                    return Err(format!("E-value cutoff must be finite and >= 0 (got {v})"));
                }
                evalue_opt = Some(e);
            }
            "-b" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid '-b {v}'"))?;
                max_scores_opt = Some(n);
            }
            "-d" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid '-d {v}'"))?;
                max_alns_opt = Some(n);
            }
            "-T" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '-T {v}'"))?;
                if n == 0 {
                    return Err("thread count '-T' must be >= 1".into());
                }
                threads = n;
            }
            "-O" => {
                out_path = Some(next_val(args, &mut i, a)?.to_string());
            }
            "-m" => {
                let v = next_val(args, &mut i, a)?;
                out_fmt = parse_out_fmt(v)?;
            }
            "-z" => {
                let v = next_val(args, &mut i, a)?;
                stats_mode = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid '-z {v}'"))?;
            }
            "-w" => {
                let v = next_val(args, &mut i, a)?;
                let w = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid '-w {v}'"))?;
                if w == 0 || w > 500 {
                    return Err(format!("alignment width '-w' must be 1..500 (got {w})"));
                }
                line_width = w;
            }
            _ => {
                // Support attached short option values like -m8, -T16, -sBL62, -f-11, -g-1, -E0.01, -b100, -d50, -Oout.txt, -z1
                if a.starts_with('-') && !a.starts_with("--") && a.len() > 2 {
                    let flag = &a[..2];
                    let val = &a[2..];
                    match flag {
                        "-s" => matrix_name = Some(val.to_string()),
                        "-f" => {
                            let n = val
                                .parse::<i32>()
                                .map_err(|_| format!("invalid gap open penalty '{a}'"))?;
                            gap_first_opt = Some(n.abs());
                        }
                        "-g" => {
                            let n = val
                                .parse::<i32>()
                                .map_err(|_| format!("invalid gap ext penalty '{a}'"))?;
                            gap_ext_opt = Some(n.abs());
                        }
                        "-E" => {
                            let e = val
                                .parse::<f64>()
                                .map_err(|_| format!("invalid E-value '{a}'"))?;
                            if !e.is_finite() || e < 0.0 {
                                return Err(format!("invalid E-value '{a}'"));
                            }
                            evalue_opt = Some(e);
                        }
                        "-b" => {
                            max_scores_opt = Some(
                                val.parse::<usize>()
                                    .map_err(|_| format!("invalid '{a}'"))?,
                            );
                        }
                        "-d" => {
                            max_alns_opt = Some(
                                val.parse::<usize>()
                                    .map_err(|_| format!("invalid '{a}'"))?,
                            );
                        }
                        "-T" => {
                            let n = val
                                .parse::<usize>()
                                .map_err(|_| format!("invalid '{a}'"))?;
                            if n == 0 {
                                return Err("thread count '-T' must be >= 1".into());
                            }
                            threads = n;
                        }
                        "-O" => out_path = Some(val.to_string()),
                        "-m" => out_fmt = parse_out_fmt(val)?,
                        "-z" => {
                            stats_mode = val
                                .parse::<i32>()
                                .map_err(|_| format!("invalid '{a}'"))?;
                        }
                        "-w" => {
                            let w = val
                                .parse::<usize>()
                                .map_err(|_| format!("invalid '{a}'"))?;
                            if w == 0 || w > 500 {
                                return Err(format!("invalid width '{a}'"));
                            }
                            line_width = w;
                        }
                        _ => {
                            // Combined boolean short flags like -QqH
                            if a[1..].bytes().all(|c| matches!(c, b'Q' | b'q' | b'H' | b'n' | b'p' | b'3' | b'i')) {
                                for c in a[1..].bytes() {
                                    match c {
                                        b'Q' | b'q' => quiet = true,
                                        b'H' => {}
                                        b'n' => is_dna = true,
                                        b'p' => is_dna = false,
                                        b'3' => strand = StrandMode::ForwardOnly,
                                        b'i' => strand = StrandMode::ReverseOnly,
                                        _ => {}
                                    }
                                }
                            } else {
                                return Err(format!("unknown option '{a}'"));
                            }
                        }
                    }
                } else {
                    return Err(format!("unknown option '{a}'"));
                }
            }
        }
        i += 1;
    }

    if positionals.len() < 2 {
        return Err(
            "missing required arguments: <query.fa> <library.fa> (run with --help for usage)".into(),
        );
    }
    if positionals.len() > 3 {
        return Err(format!(
            "unexpected extra positional argument '{}'",
            positionals[3]
        ));
    }

    let query_path = positionals[0].clone();
    let library_path = positionals[1].clone();

    if query_path != "-" && !Path::new(&query_path).exists() {
        return Err(format!("query file not found: '{query_path}'"));
    }
    if library_path != "-" && !Path::new(&library_path).exists() {
        return Err(format!("library file not found: '{library_path}'"));
    }

    let mat_spec = matrix_name.as_deref().unwrap_or("");
    let matrix = ScoringMatrix::from_name(mat_spec, is_dna)?;
    let effective_dna = is_dna || matrix.kind == SeqKind::Dna;

    let ktup = if positionals.len() == 3 {
        let k = positionals[2]
            .parse::<usize>()
            .map_err(|_| format!("invalid ktup '{}'", positionals[2]))?;
        let max_k = if effective_dna { 6 } else { 2 };
        if k == 0 || k > max_k {
            return Err(format!("ktup must be 1..={max_k} (got {k})"));
        }
        k
    } else if effective_dna {
        6
    } else {
        2
    };

    let gap_first = gap_first_opt.unwrap_or(matrix.default_gap_first);
    let gap_ext = gap_ext_opt.unwrap_or(matrix.default_gap_ext);
    let evalue_cutoff = evalue_opt.unwrap_or(if effective_dna { 2.0 } else { 10.0 });
    let max_scores = max_scores_opt.unwrap_or(50);
    let max_alns = max_alns_opt.unwrap_or(match out_fmt {
        OutputFormat::BlastTab | OutputFormat::BlastTabC => max_scores,
        _ => 20.min(max_scores),
    });

    Ok(CliAction::Run(Config {
        program,
        invoked_as: argv0.to_string(),
        argv_line: args.join(" "),
        query_path,
        library_path,
        out_path,
        matrix,
        gap_first,
        gap_ext,
        evalue_cutoff,
        max_scores,
        max_alns,
        threads,
        is_dna: effective_dna,
        strand: if effective_dna {
            strand
        } else {
            StrandMode::ForwardOnly
        },
        ktup,
        out_fmt,
        stats_mode,
        line_width,
        quiet,
        device,
        gpu_id,
        simd,
    }))
}

fn parse_out_fmt(v: &str) -> Result<OutputFormat, String> {
    match v {
        "0" => Ok(OutputFormat::Classic),
        "8" | "8B" | "8b" => Ok(OutputFormat::BlastTab),
        "8C" | "8c" | "8CB" | "8cb" => Ok(OutputFormat::BlastTabC),
        "9" | "9c" | "9d" | "9i" => Ok(OutputFormat::SummaryTab),
        "10" => Ok(OutputFormat::Machine10),
        _ => Err(format!(
            "unsupported output format '-m {v}' (supported: 0, 8, 8C, 9, 10)"
        )),
    }
}
