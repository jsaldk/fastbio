//! MMseqs2-compatible command-line parsing (same option names, value syntax and bool toggling).

use crate::params::Params;

pub struct Parsed {
    pub positional: Vec<String>,
    pub params: Params,
    pub remove_tmp_files: bool,
    pub set: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Int,
    Float,
    Bool,
    Str,
}

/// Parse an MMseqs2 "twin" value: plain `11` or `aa:11,nucl:5` -> amino-acid component.
fn twin_aa(v: &str) -> Result<String, String> {
    if !v.contains(':') {
        return Ok(v.to_string());
    }
    for part in v.split(',') {
        let mut kv = part.splitn(2, ':');
        let k = kv.next().unwrap_or("");
        let val = kv.next().ok_or_else(|| format!("malformed value '{v}'"))?;
        if k == "aa" || k == "seq" {
            return Ok(val.to_string());
        }
    }
    Err(format!("value '{v}' has no aa: component"))
}

fn parse_bool(v: &str) -> Result<bool, String> {
    match v {
        "1" | "true" | "TRUE" | "True" | "yes" => Ok(true),
        "0" | "false" | "FALSE" | "False" | "no" => Ok(false),
        _ => Err(format!("invalid boolean '{v}'")),
    }
}

/// Options accepted for drop-in compatibility that do not change results of this engine
/// (temporary-file, memory, index and I/O tuning of the upstream on-disk pipeline).
const NO_EFFECT: &[(&str, Kind)] = &[
    ("--split-memory-limit", Kind::Str),
    ("--split", Kind::Int),
    ("--split-mode", Kind::Int),
    ("--db-load-mode", Kind::Int),
    ("--compressed", Kind::Int),
    ("--write-lookup", Kind::Int),
    ("--createdb-mode", Kind::Int),
    ("--shuffle", Kind::Int),
    ("--create-lookup", Kind::Int),
    ("--mpi-runner", Kind::Str),
    ("--force-reuse", Kind::Bool),
    ("--write-db", Kind::Int),
    ("--db-output", Kind::Bool),
    ("--dbtype", Kind::Int),
    ("--id-offset", Kind::Int),
    ("--max-seq-len", Kind::Int),
    ("--split-aa", Kind::Bool),
    ("--prefilter-split-memory", Kind::Str),
    ("--adjust-kmer-len", Kind::Bool),
    ("--ignore-multi-kmer", Kind::Bool),
    ("--check-compatible", Kind::Int),
    ("--search-type", Kind::Int),
];

pub fn parse(args: &[String], mut params: Params) -> Result<Parsed, String> {
    let mut positional = Vec::new();
    let mut remove_tmp = true;
    let mut set = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let is_opt = a.starts_with('-') && a.len() > 1 && a.parse::<f64>().is_err();
        if !is_opt {
            positional.push(a.to_string());
            i += 1;
            continue;
        }
        let kind = option_kind(a).ok_or_else(|| format!("unrecognized parameter \"{a}\""))?;
        let value: Option<String> = if kind == Kind::Bool {
            if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                i += 1;
                Some(args[i].clone())
            } else {
                None
            }
        } else {
            if i + 1 >= args.len() {
                return Err(format!("missing value for {a}"));
            }
            i += 1;
            Some(args[i].clone())
        };
        i += 1;
        set.push(a.to_string());
        let v = value.unwrap_or_default();
        let int = |v: &str| -> Result<i64, String> { twin_aa(v)?.parse::<i64>().map_err(|_| format!("{a}: invalid integer '{v}'")) };
        let flt = |v: &str| -> Result<f64, String> { twin_aa(v)?.parse::<f64>().map_err(|_| format!("{a}: invalid number '{v}'")) };
        // bool: no value toggles (upstream behaviour)
        let b = |cur: bool, v: &str| -> Result<bool, String> { if v.is_empty() { Ok(!cur) } else { parse_bool(v) } };
        let p = &mut params;
        match a {
            "--threads" => p.threads = int(&v)?.max(1) as usize,
            "-v" => p.verbosity = int(&v)? as u8,
            "--gpu" => p.device = if int(&v)? != 0 { "gpu".into() } else { "cpu".into() },
            "--device" => {
                if !["auto", "gpu", "cpu"].contains(&v.as_str()) {
                    return Err(format!("--device must be auto, gpu or cpu (got '{v}')"));
                }
                p.device = v.clone()
            }
            "-s" => p.sensitivity = flt(&v)? as f32,
            "-k" => p.kmer_size = int(&v)? as usize,
            "--max-seqs" => p.max_seqs = int(&v)? as usize,
            "--min-ungapped-score" => p.min_ungapped_score = int(&v)? as i32,
            "--comp-bias-corr" => p.comp_bias_corr = int(&v)? != 0,
            "--comp-bias-corr-scale" => p.comp_bias_corr_scale = flt(&v)? as f32,
            "--mask" => {
                p.mask = int(&v)? != 0;
                p.linsearch_target_mask = p.mask;
            }
            "--mask-prob" => p.mask_prob = flt(&v)?,
            "--mask-lower-case" => p.mask_lower_case = int(&v)? != 0,
            "--spaced-kmer-mode" => p.spaced_kmer = int(&v)? != 0,
            "--exact-kmer-matching" => p.exact_kmer_matching = int(&v)? != 0,
            "--prefilter-mode" => p.prefilter_mode = int(&v)? as u8,
            "-e" => p.evalue = flt(&v)?,
            "-c" => p.cov = flt(&v)? as f32,
            "--cov-mode" => p.cov_mode = int(&v)? as u8,
            "--min-seq-id" => p.min_seq_id = flt(&v)? as f32,
            "--seq-id-mode" => p.seq_id_mode = int(&v)? as u8,
            "--alignment-mode" => p.alignment_mode = int(&v)? as u8,
            "--alignment-output-mode" => p.alignment_output_mode = int(&v)? as u8,
            "--gap-open" => p.gap_open = int(&v)? as i32,
            "--gap-extend" => p.gap_extend = int(&v)? as i32,
            "--max-accept" => p.max_accept = int(&v)? as usize,
            "--max-rejected" => p.max_rejected = int(&v)? as usize,
            "--min-aln-len" => p.min_aln_len = int(&v)? as usize,
            "--alt-ali" => p.alt_alignment = int(&v)? as usize,
            "--score-bias" => p.score_bias = flt(&v)? as f32,
            "-a" => p.add_backtrace = b(p.add_backtrace, &v)?,
            "--cluster-mode" => p.cluster_mode = int(&v)? as u8,
            "--cluster-steps" => p.cluster_steps = int(&v)? as usize,
            "--single-step-clustering" => p.single_step_clustering = b(p.single_step_clustering, &v)?,
            "--cluster-reassign" => p.cluster_reassign = b(p.cluster_reassign, &v)?,
            "--kmer-per-seq" => p.kmer_per_seq = int(&v)? as usize,
            "--kmer-per-seq-scale" => p.kmer_per_seq_scale = flt(&v)? as f32,
            "--similarity-type" => p.similarity_type = int(&v)? as u8,
            "--rescore-mode" => p.rescore_mode = int(&v)? as u8,
            "--filter-hits" => p.filter_hits = b(p.filter_hits, &v)?,
            "--hash-shift" => p.hash_shift = int(&v)? as u32,
            "--pick-n-sim-kmer" => p.pick_n_sim_kmer = int(&v)? as usize,
            "--result-direction" => p.result_direction = int(&v)? as u8,
            "--mask-n-repeat" => {
                let n = int(&v)?;
                if n != 0 {
                    return Err(format!("--mask-n-repeat {n} is not supported (only 0)"));
                }
            }
            "--format-mode" => p.format_mode = int(&v)? as u8,
            "--format-output" => p.format_output = Some(v.clone()),
            "--remove-tmp-files" => remove_tmp = b(remove_tmp, &v)?,
            "--sub-mat" => {
                let m = twin_aa(&v)?;
                if m != "blosum62.out" {
                    return Err(format!("--sub-mat: only blosum62.out is supported (got '{m}')"));
                }
            }
            "--seed-sub-mat" => {
                let m = twin_aa(&v)?;
                if m != "VTML80.out" && m != "blosum62.out" {
                    return Err(format!("--seed-sub-mat: only VTML80.out or blosum62.out is supported (got '{m}')"));
                }
            }
            "--alph-size" => {
                let n = int(&v)?;
                if n != 21 {
                    return Err(format!("--alph-size: only 21 is supported for search (got {n})"));
                }
            }
            _ => {
                // NO_EFFECT options: accepted, documented as no-ops for this in-memory engine
            }
        }
    }
    Ok(Parsed { positional, params, remove_tmp_files: remove_tmp, set })
}

fn option_kind(a: &str) -> Option<Kind> {
    use Kind::*;
    let k = match a {
        "--threads" | "-v" | "--gpu" | "-k" | "--max-seqs" | "--min-ungapped-score" | "--comp-bias-corr" | "--mask"
        | "--mask-lower-case" | "--spaced-kmer-mode" | "--exact-kmer-matching" | "--prefilter-mode" | "--cov-mode"
        | "--seq-id-mode" | "--alignment-mode" | "--alignment-output-mode" | "--max-accept" | "--max-rejected"
        | "--min-aln-len" | "--alt-ali" | "--cluster-mode" | "--cluster-steps" | "--kmer-per-seq" | "--similarity-type"
        | "--rescore-mode" | "--hash-shift" | "--pick-n-sim-kmer" | "--result-direction" | "--mask-n-repeat" | "--format-mode" => Int,
        "--gap-open" | "--gap-extend" | "--alph-size" => Str,
        "-s" | "--comp-bias-corr-scale" | "--mask-prob" | "-e" | "-c" | "--min-seq-id" | "--score-bias" | "--kmer-per-seq-scale" => Float,
        "-a" | "--single-step-clustering" | "--cluster-reassign" | "--filter-hits" | "--remove-tmp-files" => Bool,
        "--format-output" | "--sub-mat" | "--seed-sub-mat" | "--device" => Str,
        _ => return NO_EFFECT.iter().find(|(n, _)| *n == a).map(|(_, k)| *k),
    };
    Some(k)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }
    #[test]
    fn parses_upstream_style() {
        let p = parse(&s(&["q.fa", "t.fa", "o.m8", "tmp", "--threads", "8", "-s", "7.5", "-e", "1e-5", "--gap-open", "aa:10,nucl:5", "--remove-tmp-files", "-a", "1", "-c", "0.8"]), Params::easy_search()).unwrap();
        assert_eq!(p.positional, s(&["q.fa", "t.fa", "o.m8", "tmp"]));
        assert_eq!(p.params.threads, 8);
        assert_eq!(p.params.sensitivity, 7.5);
        assert_eq!(p.params.evalue, 1e-5);
        assert_eq!(p.params.gap_open, 10);
        assert!(!p.remove_tmp_files);
        assert!(p.params.add_backtrace);
        assert_eq!(p.params.cov, 0.8);
    }
    #[test]
    fn rejects_unknown() {
        assert!(parse(&s(&["--no-such-flag", "1"]), Params::default()).is_err());
    }
}
