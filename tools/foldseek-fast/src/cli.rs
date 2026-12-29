//! Drop-in Foldseek CLI parser and workflow dispatch.

use crate::align::AlignParams;
use crate::cluster::ClusterParams;
use crate::output::{parse_format_output, OutCol, DEFAULT_FORMAT_OUTPUT};
use crate::prefilter::PrefParams;
use crate::structure::ParseOpts;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub enum Command {
    Help(Option<String>),
    Version,
    CreateDb(CreateDbCfg),
    EasySearch(SearchCfg),
    Search(SearchCfg),
    ConvertAlis(ConvertAlisCfg),
    EasyCluster(ClusterCfg),
    Cluster(ClusterCfg),
}

pub struct CreateDbCfg {
    pub inputs: Vec<String>,
    pub out_db: String,
    pub parse_opts: ParseOpts,
    pub coord_store_mode: u8,
    pub write_lookup: bool,
    pub threads: usize,
    pub verbosity: u8,
}

pub struct SearchCfg {
    pub query_inputs: Vec<String>,
    pub target_input: String,
    pub out_path: String,
    pub tmp_dir: String,
    pub parse_opts: ParseOpts,
    pub pref: PrefParams,
    pub align: AlignParams,
    pub format_mode: u8,
    pub format_cols: Vec<OutCol>,
    pub add_backtrace: bool,
    pub verbosity: u8,
}

pub struct ConvertAlisCfg {
    pub query_db: String,
    pub target_db: String,
    pub aln_db: String,
    pub out_path: String,
    pub format_mode: u8,
    pub format_cols: Vec<OutCol>,
    pub threads: usize,
    pub verbosity: u8,
}

pub struct ClusterCfg {
    pub inputs: Vec<String>,
    pub out_prefix: String,
    pub tmp_dir: String,
    pub parse_opts: ParseOpts,
    pub params: ClusterParams,
    pub verbosity: u8,
}

pub fn usage_main() -> &'static str {
    "foldseek-fast v0.3.0 - Native Rust + AVX-512/AVX2 + Dual CUDA 13/12 drop-in replacement for Foldseek\n\
     \n\
     usage: foldseek-fast <command> [<args>]\n\
     \n\
     Supported commands:\n\
       createdb      Convert PDB/mmCIF[.gz]/tar[.gz]/directory/TSV to a Foldseek structure DB\n\
       easy-search   Structure search from PDB/mmCIF/directory/DB to BLAST-tab output\n\
       search        Structure search from queryDB against targetDB to alignmentDB\n\
       convertalis   Convert alignmentDB to BLAST-tab or custom TSV columns\n\
       easy-cluster  Structure clustering from PDB/mmCIF/directory/DB to TSV and FASTA\n\
       cluster       Structure clustering from structureDB to clusterDB\n\
     \n\
     GPU / CPU device selection:\n\
       --device auto|cpu|gpu   Execution backend (default: cpu unless --gpu 1 is set)\n\
       --gpu 0|1               Enable CUDA 13/12 GPU acceleration (equivalent to --device gpu)\n"
}

fn parse_twin_int(s: &str) -> Result<i32, String> {
    if let Ok(v) = s.parse::<i32>() {
        return Ok(v);
    }
    for part in s.split(',') {
        if let Some(rest) = part.strip_prefix("aa:") {
            if let Ok(v) = rest.parse::<i32>() {
                return Ok(v);
            }
        }
    }
    Err(format!("invalid integer value '{s}'"))
}

fn parse_bool_opt(args: &[String], i: &mut usize) -> bool {
    if *i + 1 < args.len() {
        match args[*i + 1].as_str() {
            "0" | "false" | "FALSE" => {
                *i += 1;
                return false;
            }
            "1" | "true" | "TRUE" => {
                *i += 1;
                return true;
            }
            _ => {}
        }
    }
    true
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing value for option {flag}"));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

pub fn parse_args(args: &[String]) -> Result<Command, String> {
    if args.len() < 2 {
        return Ok(Command::Help(None));
    }
    let cmd = args[1].as_str();
    match cmd {
        "-h" | "--help" | "help" => Ok(Command::Help(args.get(2).cloned())),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "createdb" => parse_createdb(&args[2..]),
        "easy-search" => parse_search(&args[2..], true),
        "search" => parse_search(&args[2..], false),
        "convertalis" => parse_convertalis(&args[2..]),
        "easy-cluster" => parse_cluster(&args[2..], true),
        "cluster" => parse_cluster(&args[2..], false),
        other => Err(format!(
            "unsupported Foldseek command '{other}' (supported: createdb, easy-search, search, convertalis, easy-cluster, cluster)"
        )),
    }
}

fn parse_createdb(args: &[String]) -> Result<Command, String> {
    let mut pos = Vec::new();
    let mut parse_opts = ParseOpts::default();
    let mut coord_store_mode = 2u8;
    let mut write_lookup = true;
    let mut threads = 0usize;
    let mut verbosity = 3u8;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => return Ok(Command::Help(Some("createdb".into()))),
            "--threads" => threads = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "-v" => verbosity = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--coord-store-mode" => {
                coord_store_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                if coord_store_mode != 1 && coord_store_mode != 2 {
                    return Err(format!("invalid --coord-store-mode {coord_store_mode} (expected 1 or 2)"));
                }
            }
            "--chain-name-mode" => {
                parse_opts.chain_name_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--model-name-mode" => {
                parse_opts.model_name_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--mask-bfactor-threshold" => {
                parse_opts.mask_bfactor_thr = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--write-lookup" => write_lookup = parse_bool_opt(args, &mut i),
            "--input-format" | "--db-extraction-mode" | "--distance-threshold" | "--file-include" | "--file-exclude" | "--gpu" => {
                let _ = next_val(args, &mut i, a)?;
            }
            "--prostt5-model" => {
                return Err("--prostt5-model is not supported in foldseek-fast".into());
            }
            _ if a.starts_with('-') => return Err(format!("unknown option '{a}' for createdb")),
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }
    if pos.len() < 2 {
        return Err("usage: foldseek-fast createdb <input...> <outDB> [options]".into());
    }
    let out_db = pos.pop().unwrap();
    Ok(Command::CreateDb(CreateDbCfg {
        inputs: pos,
        out_db,
        parse_opts,
        coord_store_mode,
        write_lookup,
        threads,
        verbosity,
    }))
}

fn parse_search(args: &[String], easy: bool) -> Result<Command, String> {
    let mut pos = Vec::new();
    let mut parse_opts = ParseOpts::default();
    let mut pref = PrefParams {
        mode: 0,
        sensitivity: 9.5,
        kmer_size: 6,
        spaced_kmer: true,
        exact_kmer: false,
        diag_score: true,
        comp_bias_corr: true,
        comp_bias_corr_scale: 1.0,
        min_ungapped_score: 30,
        max_seqs: 1000,
        cov: 0.0,
        cov_mode: 0,
        threads: 0,
        device: "cpu".into(),
        same_db: false,
    };
    let mut align = AlignParams {
        alignment_type: 2,
        gap_open: 10,
        gap_extend: 1,
        comp_bias_corr: true,
        comp_bias_corr_scale: 1.0,
        evalue_thr: 10.0,
        min_seq_id: 0.0,
        seq_id_mode: 0,
        min_aln_len: 0,
        cov: 0.0,
        cov_mode: 0,
        tmscore_thr: 0.0,
        tmscore_thr_mode: 0,
        lddt_thr: 0.0,
        sort_by_structure_bits: true,
        need_cigar: false,
        need_trace: true,
        need_tm: false,
        need_lddt: false,
        need_tm_full: false,
        max_accept: usize::MAX,
        max_rejected: usize::MAX,
        threads: 0,
        device: "cpu".into(),
        same_db: false,
    };
    let mut format_mode = 0u8;
    let mut format_spec = DEFAULT_FORMAT_OUTPUT.to_string();
    let mut add_backtrace = false;
    let mut verbosity = 3u8;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => return Ok(Command::Help(Some(if easy { "easy-search" } else { "search" }.into()))),
            "-s" => pref.sensitivity = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "-k" => pref.kmer_size = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "-e" => align.evalue_thr = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "-c" => {
                let v: f32 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                pref.cov = v;
                align.cov = v;
            }
            "--cov-mode" => {
                let v: u8 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                pref.cov_mode = v;
                align.cov_mode = v;
            }
            "--max-seqs" => pref.max_seqs = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--min-seq-id" => align.min_seq_id = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--seq-id-mode" => align.seq_id_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--min-aln-len" => align.min_aln_len = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--alignment-type" => {
                let v: u8 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                if v > 2 {
                    return Err(format!("unsupported --alignment-type {v} (supported: 0=3Di, 1=TMalign, 2=3Di+AA)"));
                }
                align.alignment_type = v;
            }
            "--prefilter-mode" => {
                let v: u8 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                if v > 2 {
                    return Err(format!("unsupported --prefilter-mode {v} (supported: 0, 1, 2)"));
                }
                pref.mode = v;
            }
            "--exhaustive-search" => {
                if parse_bool_opt(args, &mut i) {
                    pref.mode = 2;
                }
            }
            "--comp-bias-corr" => {
                let b = parse_bool_opt(args, &mut i);
                pref.comp_bias_corr = b;
                align.comp_bias_corr = b;
            }
            "--comp-bias-corr-scale" => {
                let v: f32 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                pref.comp_bias_corr_scale = v;
                align.comp_bias_corr_scale = v;
            }
            "--min-ungapped-score" => {
                pref.min_ungapped_score = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--diag-score" => pref.diag_score = parse_bool_opt(args, &mut i),
            "--exact-kmer-matching" => pref.exact_kmer = parse_bool_opt(args, &mut i),
            "--spaced-kmer-mode" => pref.spaced_kmer = parse_bool_opt(args, &mut i),
            "--gap-open" => align.gap_open = parse_twin_int(next_val(args, &mut i, a)?)?,
            "--gap-extend" => align.gap_extend = parse_twin_int(next_val(args, &mut i, a)?)?,
            "--tmscore-threshold" => {
                align.tmscore_thr = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--tmscore-threshold-mode" => {
                align.tmscore_thr_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--lddt-threshold" => {
                align.lddt_thr = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--sort-by-structure-bits" => align.sort_by_structure_bits = parse_bool_opt(args, &mut i),
            "--format-mode" => format_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--format-output" => format_spec = next_val(args, &mut i, a)?.to_string(),
            "-a" => add_backtrace = parse_bool_opt(args, &mut i),
            "--max-accept" => align.max_accept = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--max-rejected" => align.max_rejected = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--threads" => {
                let t: usize = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                pref.threads = t;
                align.threads = t;
            }
            "--gpu" => {
                let b = parse_bool_opt(args, &mut i);
                let dev = if b { "gpu" } else { "cpu" };
                pref.device = dev.into();
                align.device = dev.into();
            }
            "--device" => {
                let dev = next_val(args, &mut i, a)?.to_ascii_lowercase();
                if !matches!(dev.as_str(), "auto" | "cpu" | "gpu") {
                    return Err(format!("invalid --device '{dev}' (expected auto, cpu, or gpu)"));
                }
                pref.device = dev.clone();
                align.device = dev;
            }
            "--chain-name-mode" => {
                parse_opts.chain_name_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--model-name-mode" => {
                parse_opts.model_name_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--mask-bfactor-threshold" => {
                parse_opts.mask_bfactor_thr = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "-v" => verbosity = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--remove-tmp-files" | "--mask" | "--mask-lower-case" | "--exact-tmscore" => {
                let _ = parse_bool_opt(args, &mut i);
            }
            "--mask-prob" | "--mask-n-repeat" | "--alignment-mode" | "--alignment-output-mode" | "--split"
            | "--split-mode" | "--split-memory-limit" | "--db-load-mode" | "--num-iterations" | "--alt-ali" => {
                let _ = next_val(args, &mut i, a)?;
            }
            _ if a.starts_with('-') => return Err(format!("unknown option '{a}'")),
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }

    if pos.len() < 4 {
        return Err(format!(
            "usage: foldseek-fast {} <query> <target> <output> <tmpDir> [options]",
            if easy { "easy-search" } else { "search" }
        ));
    }
    let tmp_dir = pos.pop().unwrap();
    let out_path = pos.pop().unwrap();
    let target_input = pos.pop().unwrap();
    let query_inputs = pos;

    let format_cols = parse_format_output(&format_spec)?;
    align.need_cigar = add_backtrace || format_cols.iter().any(|c| c.needs_cigar());
    align.need_tm = format_cols.iter().any(|c| c.needs_tm());
    align.need_lddt = format_cols.iter().any(|c| c.needs_lddt());
    align.need_tm_full = format_cols.iter().any(|c| c.needs_tm_full());

    let cfg = SearchCfg {
        query_inputs,
        target_input,
        out_path,
        tmp_dir,
        parse_opts,
        pref,
        align,
        format_mode,
        format_cols,
        add_backtrace,
        verbosity,
    };
    Ok(if easy { Command::EasySearch(cfg) } else { Command::Search(cfg) })
}

fn parse_convertalis(args: &[String]) -> Result<Command, String> {
    let mut pos = Vec::new();
    let mut format_mode = 0u8;
    let mut format_spec = DEFAULT_FORMAT_OUTPUT.to_string();
    let mut threads = 0usize;
    let mut verbosity = 3u8;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => return Ok(Command::Help(Some("convertalis".into()))),
            "--format-mode" => format_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--format-output" => format_spec = next_val(args, &mut i, a)?.to_string(),
            "--threads" => threads = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "-v" => verbosity = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--exact-tmscore" | "--compressed" | "--db-output" => {
                let _ = parse_bool_opt(args, &mut i);
            }
            "--gap-open" | "--gap-extend" | "--sub-mat" | "--db-load-mode" => {
                let _ = next_val(args, &mut i, a)?;
            }
            _ if a.starts_with('-') => return Err(format!("unknown option '{a}' for convertalis")),
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }
    if pos.len() != 4 {
        return Err("usage: foldseek-fast convertalis <queryDB> <targetDB> <alnDB> <out.m8> [options]".into());
    }
    let format_cols = parse_format_output(&format_spec)?;
    Ok(Command::ConvertAlis(ConvertAlisCfg {
        query_db: pos[0].clone(),
        target_db: pos[1].clone(),
        aln_db: pos[2].clone(),
        out_path: pos[3].clone(),
        format_mode,
        format_cols,
        threads,
        verbosity,
    }))
}

fn parse_cluster(args: &[String], easy: bool) -> Result<Command, String> {
    let mut pos = Vec::new();
    let mut parse_opts = ParseOpts::default();
    let mut pref = PrefParams {
        mode: 0,
        sensitivity: 8.0,
        kmer_size: 6,
        spaced_kmer: true,
        exact_kmer: false,
        diag_score: true,
        comp_bias_corr: true,
        comp_bias_corr_scale: 0.65,
        min_ungapped_score: 30,
        max_seqs: 1000,
        cov: 0.8,
        cov_mode: 0,
        threads: 0,
        device: "cpu".into(),
        same_db: true,
    };
    let mut align = AlignParams {
        alignment_type: 2,
        gap_open: 10,
        gap_extend: 1,
        comp_bias_corr: true,
        comp_bias_corr_scale: 0.65,
        evalue_thr: 0.01,
        min_seq_id: 0.0,
        seq_id_mode: 0,
        min_aln_len: 0,
        cov: 0.8,
        cov_mode: 0,
        tmscore_thr: 0.0,
        tmscore_thr_mode: 0,
        lddt_thr: 0.0,
        sort_by_structure_bits: false,
        need_cigar: false,
        need_trace: false,
        need_tm: false,
        need_lddt: false,
        need_tm_full: false,
        max_accept: usize::MAX,
        max_rejected: usize::MAX,
        threads: 0,
        device: "cpu".into(),
        same_db: true,
    };
    let mut cluster_mode = 0u8;
    let mut max_iterations = 1000i32;
    let mut cluster_steps = 3usize;
    let mut single_step = false;
    let mut verbosity = 3u8;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => return Ok(Command::Help(Some(if easy { "easy-cluster" } else { "cluster" }.into()))),
            "-s" => pref.sensitivity = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "-k" => pref.kmer_size = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "-e" => align.evalue_thr = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "-c" => {
                let v: f32 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                pref.cov = v;
                align.cov = v;
            }
            "--cov-mode" => {
                let v: u8 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                pref.cov_mode = v;
                align.cov_mode = v;
            }
            "--min-seq-id" => align.min_seq_id = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--seq-id-mode" => align.seq_id_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--min-aln-len" => align.min_aln_len = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--max-seqs" => pref.max_seqs = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--tmscore-threshold" => {
                align.tmscore_thr = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--tmscore-threshold-mode" => {
                align.tmscore_thr_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--lddt-threshold" => {
                align.lddt_thr = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--alignment-type" => {
                let v: u8 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                if v > 2 {
                    return Err(format!("unsupported --alignment-type {v} (supported: 0, 1, 2)"));
                }
                align.alignment_type = v;
            }
            "--prefilter-mode" => {
                let v: u8 = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                if v > 2 {
                    return Err(format!("unsupported --prefilter-mode {v}"));
                }
                pref.mode = v;
            }
            "--cluster-mode" => {
                cluster_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                if cluster_mode > 3 {
                    return Err(format!("invalid --cluster-mode {cluster_mode} (expected 0..=3)"));
                }
            }
            "--max-iterations" => max_iterations = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--cluster-steps" => cluster_steps = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--single-step-clustering" => single_step = parse_bool_opt(args, &mut i),
            "--comp-bias-corr" => {
                let b = parse_bool_opt(args, &mut i);
                pref.comp_bias_corr = b;
                align.comp_bias_corr = b;
            }
            "--gap-open" => align.gap_open = parse_twin_int(next_val(args, &mut i, a)?)?,
            "--gap-extend" => align.gap_extend = parse_twin_int(next_val(args, &mut i, a)?)?,
            "--threads" => {
                let t: usize = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
                pref.threads = t;
                align.threads = t;
            }
            "--gpu" => {
                let b = parse_bool_opt(args, &mut i);
                let dev = if b { "gpu" } else { "cpu" };
                pref.device = dev.into();
                align.device = dev.into();
            }
            "--device" => {
                let dev = next_val(args, &mut i, a)?.to_ascii_lowercase();
                if !matches!(dev.as_str(), "auto" | "cpu" | "gpu") {
                    return Err(format!("invalid --device '{dev}'"));
                }
                pref.device = dev.clone();
                align.device = dev;
            }
            "--chain-name-mode" => {
                parse_opts.chain_name_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "--model-name-mode" => {
                parse_opts.model_name_mode = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?;
            }
            "-v" => verbosity = next_val(args, &mut i, a)?.parse().map_err(|_| format!("invalid {a}"))?,
            "--remove-tmp-files" | "--cluster-reassign" | "--diag-score" | "--mask" | "--mask-lower-case"
            | "--spaced-kmer-mode" | "--exact-kmer-matching" | "--sort-by-structure-bits" => {
                let _ = parse_bool_opt(args, &mut i);
            }
            "--min-ungapped-score" | "--similarity-type" | "--kmer-per-seq" | "--split" | "--split-mode"
            | "--split-memory-limit" | "--alignment-mode" => {
                let _ = next_val(args, &mut i, a)?;
            }
            _ if a.starts_with('-') => return Err(format!("unknown option '{a}'")),
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }
    if pos.len() < 3 {
        return Err(format!(
            "usage: foldseek-fast {} <input...> <outPrefix> <tmpDir> [options]",
            if easy { "easy-cluster" } else { "cluster" }
        ));
    }
    let tmp_dir = pos.pop().unwrap();
    let out_prefix = pos.pop().unwrap();
    let cfg = ClusterCfg {
        inputs: pos,
        out_prefix,
        tmp_dir,
        parse_opts,
        params: ClusterParams {
            pref,
            align,
            cluster_mode,
            max_iterations,
            cluster_steps,
            single_step,
        },
        verbosity,
    };
    Ok(if easy { Command::EasyCluster(cfg) } else { Command::Cluster(cfg) })
}
