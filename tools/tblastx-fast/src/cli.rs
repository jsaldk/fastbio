//! Full NCBI BLAST+ 2.9.0 `tblastx` CLI parser + FastBio runtime options (`--device`, `--gpu`, `--simd`, `--info`).

use crate::gencode::{genetic_code, Strand};
use crate::matrix::load_matrix;
use crate::seg::SegParams;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutFmtKind {
    Pairwise,       // 0
    Tabular,        // 6
    TabularComment, // 7
    Csv,            // 10
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TabCol {
    QSeqId,
    SSeqId,
    QAcc,
    SAcc,
    QAccVer,
    SAccVer,
    PIdent,
    Length,
    Mismatch,
    GapOpen,
    Gaps,
    QStart,
    QEnd,
    SStart,
    SEnd,
    EValue,
    BitScore,
    Score,
    QLen,
    SLen,
    QFrame,
    SFrame,
    Frames,
    QSeq,
    SSeq,
    NIdent,
    Positive,
    PPos,
    QTitle,
    STitle,
    QCovHsp,
    QCovS,
}

impl TabCol {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "qseqid" => Ok(Self::QSeqId),
            "sseqid" => Ok(Self::SSeqId),
            "qacc" => Ok(Self::QAcc),
            "sacc" => Ok(Self::SAcc),
            "qaccver" => Ok(Self::QAccVer),
            "saccver" => Ok(Self::SAccVer),
            "pident" => Ok(Self::PIdent),
            "length" => Ok(Self::Length),
            "mismatch" => Ok(Self::Mismatch),
            "gapopen" => Ok(Self::GapOpen),
            "gaps" => Ok(Self::Gaps),
            "qstart" => Ok(Self::QStart),
            "qend" => Ok(Self::QEnd),
            "sstart" => Ok(Self::SStart),
            "send" => Ok(Self::SEnd),
            "evalue" => Ok(Self::EValue),
            "bitscore" => Ok(Self::BitScore),
            "score" => Ok(Self::Score),
            "qlen" => Ok(Self::QLen),
            "slen" => Ok(Self::SLen),
            "qframe" => Ok(Self::QFrame),
            "sframe" => Ok(Self::SFrame),
            "frames" => Ok(Self::Frames),
            "qseq" => Ok(Self::QSeq),
            "sseq" => Ok(Self::SSeq),
            "nident" => Ok(Self::NIdent),
            "positive" => Ok(Self::Positive),
            "ppos" => Ok(Self::PPos),
            "qtitle" => Ok(Self::QTitle),
            "stitle" => Ok(Self::STitle),
            "qcovhsp" => Ok(Self::QCovHsp),
            "qcovs" => Ok(Self::QCovS),
            _ => Err(format!("Unsupported -outfmt column specifier '{s}'")),
        }
    }

    pub fn header_label(self) -> &'static str {
        match self {
            Self::QSeqId => "query acc.ver",
            Self::SSeqId => "subject acc.ver",
            Self::QAcc => "query acc.",
            Self::SAcc => "subject acc.",
            Self::QAccVer => "query acc.ver",
            Self::SAccVer => "subject acc.ver",
            Self::PIdent => "% identity",
            Self::Length => "alignment length",
            Self::Mismatch => "mismatches",
            Self::GapOpen => "gap opens",
            Self::Gaps => "gaps",
            Self::QStart => "q. start",
            Self::QEnd => "q. end",
            Self::SStart => "s. start",
            Self::SEnd => "s. end",
            Self::EValue => "evalue",
            Self::BitScore => "bit score",
            Self::Score => "score",
            Self::QLen => "query length",
            Self::SLen => "subject length",
            Self::QFrame => "query frame",
            Self::SFrame => "sbjct frame",
            Self::Frames => "query/sbjct frames",
            Self::QSeq => "query seq",
            Self::SSeq => "subject seq",
            Self::NIdent => "identical",
            Self::Positive => "positives",
            Self::PPos => "% positives",
            Self::QTitle => "query title",
            Self::STitle => "subject title",
            Self::QCovHsp => "% query coverage per hsp",
            Self::QCovS => "% query coverage per subject",
        }
    }
}

pub fn default_tab_cols() -> Vec<TabCol> {
    vec![
        TabCol::QSeqId,
        TabCol::SSeqId,
        TabCol::PIdent,
        TabCol::Length,
        TabCol::Mismatch,
        TabCol::GapOpen,
        TabCol::QStart,
        TabCol::QEnd,
        TabCol::SStart,
        TabCol::SEnd,
        TabCol::EValue,
        TabCol::BitScore,
    ]
}

#[derive(Clone, Debug)]
pub struct OutFmt {
    pub kind: OutFmtKind,
    pub cols: Vec<TabCol>,
    pub delim: String,
}

impl Default for OutFmt {
    fn default() -> Self {
        Self {
            kind: OutFmtKind::Pairwise,
            cols: default_tab_cols(),
            delim: "\t".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CliArgs {
    pub show_help: bool,
    pub show_version: bool,
    pub show_info: bool,

    pub query: String,
    pub db: Option<String>,
    pub subject: Option<String>,
    pub out: String,
    pub outfmt: OutFmt,

    pub evalue: f64,
    pub matrix: String,
    pub word_size: u32,
    pub threshold: Option<i32>,
    pub window_size: Option<i32>,
    pub xdrop_ungap: f64,
    pub sum_stats: bool,
    pub max_intron_length: usize,

    pub query_gencode: u32,
    pub db_gencode: u32,
    pub strand: Strand,
    pub seg: Option<SegParams>,
    pub soft_masking: bool,

    pub max_target_seqs: Option<usize>,
    pub max_hsps: Option<usize>,
    pub num_descriptions: usize,
    pub num_alignments: usize,
    pub qcov_hsp_perc: f64,
    pub dbsize: Option<i64>,
    pub searchsp: Option<i64>,
    pub num_threads: usize,

    pub device: DeviceMode,
    pub gpu_id: i32,
    pub simd_override: Option<i32>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            show_help: false,
            show_version: false,
            show_info: false,
            query: "-".into(),
            db: None,
            subject: None,
            out: "-".into(),
            outfmt: OutFmt::default(),
            evalue: 10.0,
            matrix: "BLOSUM62".into(),
            word_size: 3,
            threshold: None,
            window_size: None,
            xdrop_ungap: 7.0,
            sum_stats: true,
            max_intron_length: 0,
            query_gencode: 1,
            db_gencode: 1,
            strand: Strand::Both,
            seg: Some(SegParams::default()),
            soft_masking: false,
            max_target_seqs: None,
            max_hsps: None,
            num_descriptions: 500,
            num_alignments: 250,
            qcov_hsp_perc: 0.0,
            dbsize: None,
            searchsp: None,
            num_threads: 1,
            device: DeviceMode::Cpu,
            gpu_id: 0,
            simd_override: None,
        }
    }
}

pub fn parse_outfmt(spec: &str) -> Result<OutFmt, String> {
    let tokens: Vec<&str> = spec.split_whitespace().collect();
    if tokens.is_empty() {
        return Err("Empty -outfmt specification".into());
    }
    let kind = match tokens[0] {
        "0" => OutFmtKind::Pairwise,
        "6" => OutFmtKind::Tabular,
        "7" => OutFmtKind::TabularComment,
        "10" => OutFmtKind::Csv,
        other => {
            return Err(format!(
                "Unsupported -outfmt '{other}'. Supported formats: 0, 6, 7, 10."
            ));
        }
    };
    let mut delim = if kind == OutFmtKind::Csv {
        ",".to_string()
    } else {
        "\t".to_string()
    };
    if tokens.len() == 1 {
        return Ok(OutFmt {
            kind,
            cols: default_tab_cols(),
            delim,
        });
    }
    if kind == OutFmtKind::Pairwise {
        return Err("-outfmt 0 does not accept custom column specifiers".into());
    }
    let mut cols = Vec::new();
    for &tok in &tokens[1..] {
        if let Some(d) = tok.strip_prefix("delim=") {
            delim = d.to_string();
        } else {
            cols.push(TabCol::parse(tok)?);
        }
    }
    if cols.is_empty() {
        cols = default_tab_cols();
    }
    Ok(OutFmt { kind, cols, delim })
}

fn parse_seg(val: &str) -> Result<Option<SegParams>, String> {
    let v = val.trim();
    if v.eq_ignore_ascii_case("no") || v.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if v.eq_ignore_ascii_case("yes") || v.eq_ignore_ascii_case("true") {
        return Ok(Some(SegParams::default()));
    }
    let parts: Vec<&str> = v.split_whitespace().collect();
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
        if w == 0 || lo < 0.0 || hi < lo {
            return Err(format!("Invalid -seg parameters '{val}'"));
        }
        return Ok(Some(SegParams { window: w, locut: lo, hicut: hi }));
    }
    Err(format!(
        "Invalid -seg argument '{val}'. Expected 'yes', 'no', or 'window locut hicut'."
    ))
}

fn parse_bool(val: &str, flag: &str) -> Result<bool, String> {
    match val.to_ascii_lowercase().as_str() {
        "true" | "yes" | "1" => Ok(true),
        "false" | "no" | "0" => Ok(false),
        _ => Err(format!("Invalid boolean value '{val}' for {flag}")),
    }
}

pub fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    let mut cfg = CliArgs::default();
    let mut i = 1usize;
    let mut saw_num_desc_or_aln = false;

    while i < args.len() {
        let a = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            if *idx >= args.len() {
                return Err(format!("Missing value for {flag}"));
            }
            Ok(args[*idx].clone())
        };

        match a {
            "-h" | "-help" | "--help" => {
                cfg.show_help = true;
                return Ok(cfg);
            }
            "-version" | "--version" => {
                cfg.show_version = true;
                return Ok(cfg);
            }
            "--info" => {
                cfg.show_info = true;
                return Ok(cfg);
            }
            "-query" => cfg.query = next_val(&mut i, a)?,
            "-db" => cfg.db = Some(next_val(&mut i, a)?),
            "-subject" => cfg.subject = Some(next_val(&mut i, a)?),
            "-out" => cfg.out = next_val(&mut i, a)?,
            "-outfmt" => {
                let s = next_val(&mut i, a)?;
                cfg.outfmt = parse_outfmt(&s)?;
            }
            "-evalue" => {
                let s = next_val(&mut i, a)?;
                cfg.evalue = s.parse::<f64>().map_err(|_| format!("Invalid -evalue '{s}'"))?;
                if !cfg.evalue.is_finite() || cfg.evalue <= 0.0 {
                    return Err(format!("-evalue must be positive (got '{s}')"));
                }
            }
            "-matrix" => cfg.matrix = next_val(&mut i, a)?,
            "-word_size" => {
                let s = next_val(&mut i, a)?;
                cfg.word_size = s.parse::<u32>().map_err(|_| format!("Invalid -word_size '{s}'"))?;
                if cfg.word_size < 2 || cfg.word_size > 3 {
                    return Err(format!("-word_size must be 2 or 3 (got '{s}')"));
                }
            }
            "-threshold" => {
                let s = next_val(&mut i, a)?;
                let v = s.parse::<f64>().map_err(|_| format!("Invalid -threshold '{s}'"))?;
                if !v.is_finite() || v < 0.0 {
                    return Err(format!("-threshold must be >= 0 (got '{s}')"));
                }
                cfg.threshold = Some(v.round() as i32);
            }
            "-window_size" => {
                let s = next_val(&mut i, a)?;
                let v = s.parse::<i32>().map_err(|_| format!("Invalid -window_size '{s}'"))?;
                if !(0..=1024).contains(&v) {
                    return Err(format!("-window_size must be in 0..=1024 (got '{s}')"));
                }
                cfg.window_size = Some(v);
            }
            "-xdrop_ungap" => {
                let s = next_val(&mut i, a)?;
                cfg.xdrop_ungap = s.parse::<f64>().map_err(|_| format!("Invalid -xdrop_ungap '{s}'"))?;
                if !cfg.xdrop_ungap.is_finite() || cfg.xdrop_ungap <= 0.0 {
                    return Err(format!("-xdrop_ungap must be > 0 (got '{s}')"));
                }
            }
            "-sum_stats" => {
                let s = next_val(&mut i, a)?;
                cfg.sum_stats = parse_bool(&s, a)?;
            }
            "-max_intron_length" => {
                let s = next_val(&mut i, a)?;
                cfg.max_intron_length = s
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -max_intron_length '{s}'"))?;
            }
            "-query_gencode" => {
                let s = next_val(&mut i, a)?;
                cfg.query_gencode = s.parse::<u32>().map_err(|_| format!("Invalid -query_gencode '{s}'"))?;
            }
            "-db_gencode" => {
                let s = next_val(&mut i, a)?;
                cfg.db_gencode = s.parse::<u32>().map_err(|_| format!("Invalid -db_gencode '{s}'"))?;
            }
            "-strand" => {
                let s = next_val(&mut i, a)?;
                cfg.strand = match s.to_ascii_lowercase().as_str() {
                    "both" => Strand::Both,
                    "plus" => Strand::Plus,
                    "minus" => Strand::Minus,
                    _ => return Err(format!("Invalid -strand '{s}'. Expected both, plus, or minus.")),
                };
            }
            "-seg" => {
                let s = next_val(&mut i, a)?;
                cfg.seg = parse_seg(&s)?;
            }
            "-soft_masking" => {
                let s = next_val(&mut i, a)?;
                cfg.soft_masking = parse_bool(&s, a)?;
            }
            "-max_target_seqs" => {
                let s = next_val(&mut i, a)?;
                let v = s.parse::<usize>().map_err(|_| format!("Invalid -max_target_seqs '{s}'"))?;
                if v == 0 {
                    return Err("-max_target_seqs must be >= 1".into());
                }
                cfg.max_target_seqs = Some(v);
            }
            "-max_hsps" => {
                let s = next_val(&mut i, a)?;
                let v = s.parse::<usize>().map_err(|_| format!("Invalid -max_hsps '{s}'"))?;
                if v == 0 {
                    return Err("-max_hsps must be >= 1".into());
                }
                cfg.max_hsps = Some(v);
            }
            "-num_descriptions" => {
                let s = next_val(&mut i, a)?;
                cfg.num_descriptions = s.parse::<usize>().map_err(|_| format!("Invalid -num_descriptions '{s}'"))?;
                saw_num_desc_or_aln = true;
            }
            "-num_alignments" => {
                let s = next_val(&mut i, a)?;
                cfg.num_alignments = s.parse::<usize>().map_err(|_| format!("Invalid -num_alignments '{s}'"))?;
                saw_num_desc_or_aln = true;
            }
            "-qcov_hsp_perc" => {
                let s = next_val(&mut i, a)?;
                cfg.qcov_hsp_perc = s.parse::<f64>().map_err(|_| format!("Invalid -qcov_hsp_perc '{s}'"))?;
                if !cfg.qcov_hsp_perc.is_finite() || !(0.0..=100.0).contains(&cfg.qcov_hsp_perc) {
                    return Err(format!("-qcov_hsp_perc must be in 0..=100 (got '{s}')"));
                }
            }
            "-dbsize" => {
                let s = next_val(&mut i, a)?;
                let v = s.parse::<i64>().map_err(|_| format!("Invalid -dbsize '{s}'"))?;
                if v < 0 {
                    return Err("-dbsize must be >= 0".into());
                }
                cfg.dbsize = Some(v);
            }
            "-searchsp" => {
                let s = next_val(&mut i, a)?;
                let v = s.parse::<i64>().map_err(|_| format!("Invalid -searchsp '{s}'"))?;
                if v < 0 {
                    return Err("-searchsp must be >= 0".into());
                }
                cfg.searchsp = Some(v);
            }
            "-num_threads" | "-t" => {
                let s = next_val(&mut i, a)?;
                cfg.num_threads = s.parse::<usize>().map_err(|_| format!("Invalid -num_threads '{s}'"))?;
                if cfg.num_threads == 0 {
                    return Err("-num_threads must be >= 1".into());
                }
            }
            "--device" => {
                let s = next_val(&mut i, a)?;
                cfg.device = match s.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("Invalid --device '{s}'. Expected cpu, gpu, or auto.")),
                };
            }
            "--gpu" => {
                let s = next_val(&mut i, a)?;
                if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") {
                    cfg.device = DeviceMode::Cpu;
                } else if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") {
                    cfg.device = DeviceMode::Gpu;
                    cfg.gpu_id = 0;
                } else {
                    let id = s.parse::<i32>().map_err(|_| format!("Invalid --gpu '{s}'"))?;
                    if id < 0 {
                        return Err(format!("Invalid --gpu device id '{s}'"));
                    }
                    cfg.device = DeviceMode::Gpu;
                    cfg.gpu_id = id;
                }
            }
            "--simd" => {
                let s = next_val(&mut i, a)?;
                cfg.simd_override = match s.to_ascii_lowercase().as_str() {
                    "auto" => None,
                    "scalar" => Some(crate::simd::SIMD_SCALAR),
                    "avx2" => Some(crate::simd::SIMD_AVX2),
                    "avx512" => Some(crate::simd::SIMD_AVX512),
                    _ => return Err(format!("Invalid --simd '{s}'. Expected auto, avx512, avx2, or scalar.")),
                };
            }
            "-parse_deflines" | "-lcase_masking" | "-show_gis" | "-html" | "-subject_besthit" => {
                // Accepted NCBI flags without values
            }
            "-line_length" => {
                let _ = next_val(&mut i, a)?;
            }
            unknown => {
                return Err(format!("Unknown or unsupported argument: '{unknown}'"));
            }
        }
        i += 1;
    }

    // Strict fail-closed validation matching NCBI BLAST+ 2.9.0
    if cfg.db.is_some() && cfg.subject.is_some() {
        return Err("Error: -db and -subject are mutually exclusive.".into());
    }
    if cfg.db.is_none() && cfg.subject.is_none() {
        return Err("Error: either -db or -subject must be specified.".into());
    }
    if cfg.max_target_seqs.is_some() && saw_num_desc_or_aln {
        return Err("Error: -max_target_seqs is incompatible with -num_descriptions / -num_alignments.".into());
    }
    load_matrix(&cfg.matrix)?;
    genetic_code(cfg.query_gencode)?;
    genetic_code(cfg.db_gencode)?;

    Ok(cfg)
}

pub fn print_help() {
    println!(
        "tblastx-fast 0.1.0 (NCBI BLAST+ 2.9.0 tblastx clean-room drop-in)\n\
USAGE\n\
  tblastx-fast [-query <file>] (-db <nucl_db> | -subject <dna.fa[.gz]>) [options]\n\n\
OPTIONS\n\
  -query <file>            Query DNA FASTA / .fa.gz (default: stdin '-')\n\
  -db <name>               NCBI BLAST+ v4/v5 nucleotide database (.nin/.nhr/.nsq/.nal)\n\
  -subject <file>          Subject DNA FASTA / .fa.gz\n\
  -out <file>              Output file (default: stdout '-')\n\
  -outfmt <fmt>            0 (pairwise), 6 [cols], 7 [cols], 10 [cols] (default: 0)\n\
  -evalue <real>           Expectation value threshold (default: 10)\n\
  -matrix <name>           BLOSUM62, BLOSUM45, BLOSUM80, PAM30, PAM70 (default: BLOSUM62)\n\
  -word_size <2|3>         Word size (default: 3)\n\
  -threshold <int>         Neighbor word score threshold (default: matrix-dependent, 13 for BLOSUM62)\n\
  -window_size <int>       Two-hit window size, 0 for 1-hit (default: matrix-dependent, 40 for BLOSUM62)\n\
  -xdrop_ungap <real>      Ungapped X-drop in bits (default: 7.0)\n\
  -sum_stats <bool>        Use Karlin-Altschul ungapped sum statistics (default: true)\n\
  -query_gencode <int>     Query NCBI genetic code (1-6, 9-16, 21-31; default: 1)\n\
  -db_gencode <int>        Subject/DB NCBI genetic code (1-6, 9-16, 21-31; default: 1)\n\
  -strand <both|plus|minus> Query strand(s) to translate (default: both)\n\
  -seg <yes|no|W L H>      SEG low-complexity query masking (default: '12 2.2 2.5')\n\
  -soft_masking <bool>     Apply SEG only to seeding (default: false)\n\
  -max_target_seqs <int>   Max aligned subjects per query (default: 500)\n\
  -max_hsps <int>          Max HSPs per subject\n\
  -num_threads <int>       CPU worker threads (default: 1)\n\
  --device <cpu|gpu|auto>  Execution backend (default: cpu, 0 VRAM)\n\
  --gpu <0|1|id>           Opt-in GPU acceleration (CUDA 13 / CUDA 12 dlopen)\n\
  --simd <auto|avx512|avx2|scalar> Override CPU SIMD dispatch\n\
  --info                   Show CPU SIMD ISA and CUDA availability\n\
  -version                 Print version\n\
  -h, -help                Print help"
    );
}
