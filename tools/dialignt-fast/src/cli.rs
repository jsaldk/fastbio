use std::path::PathBuf;

pub const VERSION_STR: &str = "dialignt-fast 0.1.0 (clean-room DIALIGN-T 0.2.2 drop-in)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqMode {
    Protein,
    Dna,
    TranslateFull,
    TranslateLongestOrf,
    TranslateOrfFrame,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub conf_dir: Option<PathBuf>,
    pub fasta_in: Option<PathBuf>,
    pub fasta_out: Option<PathBuf>,
    pub builtin_conf: bool,

    pub debug_level: i32,
    pub max_seqs: usize,
    pub in_line_len: usize,
    pub out_line_len: usize,
    pub explicit_out_line_len: bool,

    pub score_matrix_file: Option<String>,
    pub prob_table_file: Option<String>,
    pub min_weight_p: f64,
    pub score_add: i32,
    pub even_thresh: Option<i32>,
    pub low_win_max: Option<i32>,
    pub global_min_frag: Option<i32>,
    pub min_win_avg: Option<f64>,
    pub skip_overlap_weights: bool,
    pub min_frag_len: usize,
    pub max_frag_len: Option<usize>,
    pub min_weight_thresh: f64,
    pub stripe_neighbors: bool,
    pub sensitivity: u8,
    pub suppress_unaligned_cols: bool,

    pub seq_mode: SeqMode,
    pub output_aa_only: bool,
    pub compute_prob_table: bool,

    pub threads: usize,
    pub device: DeviceMode,
    pub gpu_id: i32,
    pub simd: SimdMode,
    pub fasta_stdout: bool,
}

#[allow(clippy::large_enum_variant)]
pub enum Action {
    Help(String),
    Version(String),
    Run(Config),
}

pub fn help_text() -> String {
    format!(
        "{VERSION_STR}\n\n\
Usage: dialignt-fast [OPTIONS] <conf-directory> <fasta-file> [<fasta-out-file>]\n\
       dialignt-fast [OPTIONS] --builtin-conf <fasta-file> [<fasta-out-file>]\n\n\
DIALIGN-T v0.2.2 compatible options:\n\
  -d <int>        Debug verbosity level [DEFAULT 0]\n\
  -s <int>        Maximum number of input sequences [DEFAULT 5000]\n\
  -a <int>        Input FASTA line hint (arbitrary lines supported) [DEFAULT 100]\n\
  -c <int>        Characters per line when printing sequences [DEFAULT 60 FASTA / 50 text]\n\
  -m <file|flt>   Score matrix file name OR min average window score\n\
  -p <file>       Probability distribution file name in <conf-directory>\n\
  -w <float>      Minimum probability threshold for weight formula [DEFAULT 0.000000065]\n\
  -v <int>        Offset added to every score matrix entry [DEFAULT 0]\n\
  -t <int>        Low-score position threshold [DEFAULT PROTEIN: 4, DNA: 0]\n\
  -n <int>        Max consecutive positions for low-score window [DEFAULT PROTEIN: 4, DNA: 1]\n\
  -g <int>        Global fragment length stop criterion [DEFAULT PROTEIN: 40, DNA: 1]\n\
  -o [0|1]        Overlap weights: 0=enabled (default), 1=disabled (fast mode); bare -o sets 1\n\
  -f <int>        Minimum fragment length [DEFAULT 1]\n\
  -r <float>      Minimum fragment weight threshold [DEFAULT 0.0]\n\
  -l <0|1|2>      Sensitivity preset: 0=fast, 1=default, 2=high [DEFAULT 1]\n\
  -u <0|1>        1=sqrt(N) neighbor stripe, 0=all pairwise alignments [DEFAULT 0]\n\
  -D              Input sequences are DNA\n\
  -T              Translate DNA from start to end (cut to mod 3) and align as protein\n\
  -L              Compare only longest Open Reading Frame (ORF)\n\
  -O              Translate DNA in reading frame of longest ORF\n\
  -P              Output amino acids without retranslating back to DNA\n\
  -S              Exclude all-unaligned (all-lowercase) columns from alignment output\n\
  -C              Generate probability table saved in <conf-directory>/prob_table and exit\n\
  -h, -H, --help  Print this help message\n\
  -V, --version   Print version\n\n\
FastBio acceleration options:\n\
  --threads, -j <N>      Number of CPU worker threads [DEFAULT 1]\n\
  --device <dev>         Backend device: cpu (default) | gpu | auto\n\
  --gpu <0|1>            Shorthand for --device cpu (0) or --device gpu (1)\n\
  --gpu-id <int>         CUDA device index [DEFAULT 0]\n\
  --simd <mode>          CPU SIMD kernel: auto (default) | avx512 | avx2 | scalar\n\
  --max-frag-len <N>     Override maximum fragment length [DEFAULT 40]\n\
  --score-matrix <file>  Explicit score matrix file name in <conf-directory>\n\
  --min-win-avg <float>  Explicit min average score in low-scoring window\n\
  --builtin-conf         Use built-in BLOSUM62/DNA scoring without <conf-directory>\n\
  --fasta-stdout         Write aligned FASTA to stdout when <fasta-out-file> is omitted\n"
    )
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing value for {flag}"));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

pub fn parse_args(args: &[String]) -> Result<Action, String> {
    if args.is_empty() {
        return Err(format!("missing required arguments\n\n{}", help_text()));
    }

    let mut cfg = Config {
        conf_dir: None,
        fasta_in: None,
        fasta_out: None,
        builtin_conf: false,
        debug_level: 0,
        max_seqs: 5000,
        in_line_len: 100,
        out_line_len: 60,
        explicit_out_line_len: false,
        score_matrix_file: None,
        prob_table_file: None,
        min_weight_p: 0.000000065,
        score_add: 0,
        even_thresh: None,
        low_win_max: None,
        global_min_frag: None,
        min_win_avg: None,
        skip_overlap_weights: false,
        min_frag_len: 1,
        max_frag_len: None,
        min_weight_thresh: 0.0,
        stripe_neighbors: false,
        sensitivity: 1,
        suppress_unaligned_cols: false,
        seq_mode: SeqMode::Protein,
        output_aa_only: false,
        compute_prob_table: false,
        threads: 1,
        device: DeviceMode::Cpu,
        gpu_id: 0,
        simd: SimdMode::Auto,
        fasta_stdout: false,
    };

    let mut positional: Vec<String> = Vec::new();
    let mut i = 0usize;
    let mut end_of_opts = false;

    while i < args.len() {
        let a = args[i].as_str();
        if end_of_opts || !a.starts_with('-') || a == "-" {
            positional.push(a.to_string());
            i += 1;
            continue;
        }
        if a == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        match a {
            "-h" | "-H" | "--help" => return Ok(Action::Help(help_text())),
            "-V" | "--version" => return Ok(Action::Version(VERSION_STR.to_string())),
            "-D" => cfg.seq_mode = SeqMode::Dna,
            "-T" => cfg.seq_mode = SeqMode::TranslateFull,
            "-L" => cfg.seq_mode = SeqMode::TranslateLongestOrf,
            "-O" => cfg.seq_mode = SeqMode::TranslateOrfFrame,
            "-P" => cfg.output_aa_only = true,
            "-C" => cfg.compute_prob_table = true,
            "-S" => cfg.suppress_unaligned_cols = true,
            "--builtin-conf" => cfg.builtin_conf = true,
            "--fasta-stdout" => cfg.fasta_stdout = true,
            "-d" => {
                let v = next_val(args, &mut i, a)?;
                cfg.debug_level = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid integer for -d: '{v}'"))?;
            }
            "-s" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for -s: '{v}'"))?;
                if n == 0 {
                    return Err("-s must be >= 1".into());
                }
                cfg.max_seqs = n;
            }
            "-a" => {
                let v = next_val(args, &mut i, a)?;
                cfg.in_line_len = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for -a: '{v}'"))?;
            }
            "-c" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for -c: '{v}'"))?;
                if n == 0 {
                    return Err("-c must be >= 1".into());
                }
                cfg.out_line_len = n;
                cfg.explicit_out_line_len = true;
            }
            "-m" => {
                let v = next_val(args, &mut i, a)?;
                if let Ok(f) = v.parse::<f64>() {
                    cfg.min_win_avg = Some(f);
                } else {
                    cfg.score_matrix_file = Some(v.to_string());
                }
            }
            "--score-matrix" => {
                let v = next_val(args, &mut i, a)?;
                cfg.score_matrix_file = Some(v.to_string());
            }
            "--min-win-avg" => {
                let v = next_val(args, &mut i, a)?;
                cfg.min_win_avg = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid float for --min-win-avg: '{v}'"))?,
                );
            }
            "-p" => {
                let v = next_val(args, &mut i, a)?;
                cfg.prob_table_file = Some(v.to_string());
            }
            "-w" => {
                let v = next_val(args, &mut i, a)?;
                let f = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid float for -w: '{v}'"))?;
                if !(0.0..1.0).contains(&f) {
                    return Err("-w must be in [0, 1)".into());
                }
                cfg.min_weight_p = f;
            }
            "-v" => {
                let v = next_val(args, &mut i, a)?;
                cfg.score_add = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid integer for -v: '{v}'"))?;
            }
            "-t" => {
                let v = next_val(args, &mut i, a)?;
                cfg.even_thresh = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("invalid integer for -t: '{v}'"))?,
                );
            }
            "-n" => {
                let v = next_val(args, &mut i, a)?;
                cfg.low_win_max = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("invalid integer for -n: '{v}'"))?,
                );
            }
            "-g" => {
                let v = next_val(args, &mut i, a)?;
                let g = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid integer for -g: '{v}'"))?;
                if g < 1 {
                    return Err("-g must be >= 1".into());
                }
                cfg.global_min_frag = Some(g);
            }
            "-o" => {
                if i + 1 < args.len() && (args[i + 1] == "0" || args[i + 1] == "1") {
                    i += 1;
                    cfg.skip_overlap_weights = args[i] == "1";
                } else {
                    cfg.skip_overlap_weights = true;
                }
            }
            "-f" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for -f: '{v}'"))?;
                if n == 0 {
                    return Err("-f must be >= 1".into());
                }
                cfg.min_frag_len = n;
            }
            "-r" => {
                let v = next_val(args, &mut i, a)?;
                let f = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid float for -r: '{v}'"))?;
                if f < 0.0 || !f.is_finite() {
                    return Err("-r must be a non-negative finite number".into());
                }
                cfg.min_weight_thresh = f;
            }
            "-l" => {
                let v = next_val(args, &mut i, a)?;
                let lv = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid integer for -l: '{v}' (expected 0, 1, or 2)"))?;
                if lv > 2 {
                    return Err(format!("invalid -l '{lv}' (expected 0, 1, or 2)"));
                }
                cfg.sensitivity = lv;
            }
            "-u" => {
                let v = next_val(args, &mut i, a)?;
                match v {
                    "0" => cfg.stripe_neighbors = false,
                    "1" => cfg.stripe_neighbors = true,
                    _ => return Err(format!("invalid value for -u: '{v}' (expected 0 or 1)")),
                }
            }
            "--threads" | "-j" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for {a}: '{v}'"))?;
                if n == 0 {
                    return Err(format!("{a} must be >= 1"));
                }
                cfg.threads = n;
            }
            "--device" => {
                let v = next_val(args, &mut i, a)?;
                cfg.device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{v}' (expected cpu, gpu, or auto)")),
                };
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                cfg.device = match v {
                    "0" | "false" | "off" => DeviceMode::Cpu,
                    "1" | "true" | "on" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{v}' (expected 0 or 1)")),
                };
            }
            "--gpu-id" => {
                let v = next_val(args, &mut i, a)?;
                cfg.gpu_id = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid integer for --gpu-id: '{v}'"))?;
                if cfg.gpu_id < 0 {
                    return Err("--gpu-id must be >= 0".into());
                }
            }
            "--simd" => {
                let v = next_val(args, &mut i, a)?;
                cfg.simd = match v.to_ascii_lowercase().as_str() {
                    "auto" => SimdMode::Auto,
                    "scalar" => SimdMode::Scalar,
                    "avx2" => SimdMode::Avx2,
                    "avx512" | "avx-512" => SimdMode::Avx512,
                    _ => {
                        return Err(format!(
                            "invalid --simd '{v}' (expected auto, avx512, avx2, or scalar)"
                        ))
                    }
                };
            }
            "--max-frag-len" => {
                let v = next_val(args, &mut i, a)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer for --max-frag-len: '{v}'"))?;
                if n == 0 || n > 128 {
                    return Err("--max-frag-len must be in 1..=128".into());
                }
                cfg.max_frag_len = Some(n);
            }
            _ => {
                if let Some(rest) = a.strip_prefix("--threads=") {
                    let n = rest
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --threads='{rest}'"))?;
                    if n == 0 {
                        return Err("--threads must be >= 1".into());
                    }
                    cfg.threads = n;
                } else if let Some(rest) = a.strip_prefix("--device=") {
                    cfg.device = match rest.to_ascii_lowercase().as_str() {
                        "cpu" => DeviceMode::Cpu,
                        "gpu" | "cuda" => DeviceMode::Gpu,
                        "auto" => DeviceMode::Auto,
                        _ => return Err(format!("invalid --device='{rest}'")),
                    };
                } else if let Some(rest) = a.strip_prefix("--simd=") {
                    cfg.simd = match rest.to_ascii_lowercase().as_str() {
                        "auto" => SimdMode::Auto,
                        "scalar" => SimdMode::Scalar,
                        "avx2" => SimdMode::Avx2,
                        "avx512" | "avx-512" => SimdMode::Avx512,
                        _ => return Err(format!("invalid --simd='{rest}'")),
                    };
                } else if let Some(rest) = a.strip_prefix("--gpu=") {
                    cfg.device = match rest {
                        "0" => DeviceMode::Cpu,
                        "1" => DeviceMode::Gpu,
                        _ => return Err(format!("invalid --gpu='{rest}'")),
                    };
                } else {
                    return Err(format!("unknown option '{a}'"));
                }
            }
        }
        i += 1;
    }

    if cfg.compute_prob_table {
        if positional.is_empty() {
            return Err("-C requires <conf-directory>".into());
        }
        cfg.conf_dir = Some(PathBuf::from(&positional[0]));
        return Ok(Action::Run(cfg));
    }

    if cfg.builtin_conf {
        if positional.is_empty() || positional.len() > 2 {
            return Err("with --builtin-conf, expected <fasta-file> [<fasta-out-file>]".into());
        }
        cfg.fasta_in = Some(PathBuf::from(&positional[0]));
        if positional.len() == 2 {
            cfg.fasta_out = Some(PathBuf::from(&positional[1]));
        }
    } else {
        if positional.len() < 2 || positional.len() > 3 {
            return Err(
                "expected <conf-directory> <fasta-file> [<fasta-out-file>] (or pass --builtin-conf)"
                    .into(),
            );
        }
        cfg.conf_dir = Some(PathBuf::from(&positional[0]));
        cfg.fasta_in = Some(PathBuf::from(&positional[1]));
        if positional.len() == 3 {
            cfg.fasta_out = Some(PathBuf::from(&positional[2]));
        }
    }

    Ok(Action::Run(cfg))
}
