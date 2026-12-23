//! Command-line parsing for the `hhsearch`, `hhblits` and `hhmake` front ends.
//!
//! Port of `HHsearch::ProcessArguments`/`ProcessAllArguments` (hhsearch.cpp) and
//! `HHblits::ProcessArguments`/`ProcessAllArguments` (hhblits.cpp), including upstream
//! quirks (e.g. `-pc_prefilter_nocontxt_a` sets the hhm no-context parameter, and the
//! `strncmp` prefix matching of `-hide_c*`, `-alt*`, `-cpu*`, `-glob*`). Numeric
//! arguments use C `atoi`/`atof` semantics (leading numeric prefix, 0 on garbage).

use crate::params::{AdmixMode, Mode, Parameters, MAXSEQDIS};

/// C `atof`: parse the longest valid floating-point prefix, 0.0 if none.
pub fn atof(s: &str) -> f64 {
    let s = s.trim_start();
    let b = s.as_bytes();
    let mut end = 0;
    let mut best = 0.0f64;
    // grow the prefix while it still parses; handles "1e-3", "inf", trailing junk
    while end < b.len() {
        end += 1;
        if let Ok(v) = s[..end].parse::<f64>() {
            best = v;
        } else if end > 1 && !matches!(b[end - 1], b'e' | b'E' | b'-' | b'+' | b'.') {
            // not a partial number any more
            if s[..end - 1].parse::<f64>().is_ok() {
                break;
            }
        }
    }
    best
}

/// C `atoi`: optional sign followed by digits, 0 if none.
pub fn atoi(s: &str) -> i32 {
    let s = s.trim_start();
    let b = s.as_bytes();
    let mut i = 0;
    let mut neg = false;
    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v * 10 + (b[i] - b'0') as i64;
        if v > i32::MAX as i64 + 1 {
            break;
        }
        i += 1;
    }
    (if neg { -v } else { v }) as i32
}

#[derive(Debug)]
pub enum CliError {
    Help,
    Usage(String),
}

fn admix_from(v: i32) -> AdmixMode {
    match v {
        1 => AdmixMode::Constant,
        3 => AdmixMode::CSBlast,
        _ => AdmixMode::HHsearch,
    }
}

/// Parse `argv` (argv[0] included) for `mode` into a fully defaulted `Parameters`.
pub fn parse(mode: Mode, argv: &[String]) -> Result<Parameters, CliError> {
    let mut par = Parameters { mode, argv: argv.to_vec(), ..Default::default() };
    match mode {
        Mode::HHsearch => {
            par.prefilter = false;
            par.num_rounds = 1;
        }
        Mode::HHblits => {
            par.ndiff = 1000;
            par.prefilter = true;
            par.early_stopping_filter = true;
            par.filter_thresh = 0.01;
        }
        Mode::HHmake => {}
    }
    let blits = mode == Mode::HHblits;
    let n = argv.len();
    let mut i = 1;
    // value-taking flag helper: returns the next arg if present (upstream: `i < argc - 1`)
    macro_rules! next {
        () => {{
            if i + 1 < n {
                i += 1;
                Some(argv[i].as_str())
            } else {
                None
            }
        }};
    }
    // file-taking flag: next arg must exist and not start with '-'
    // upstream's final `else`: HH_LOG(WARNING) "Ignoring unknown option", then carry on with
    // the next argv entry (a stray value after an unknown flag gets its own warning)
    macro_rules! ignore {
        ($what:expr) => {{
            if par.v >= 1 {
                eprintln!("WARNING: Ignoring unknown {}", $what);
            }
        }};
    }
    macro_rules! file_arg {
        ($what:expr) => {{
            if i + 1 >= n || argv[i + 1].starts_with('-') {
                return Err(CliError::Usage(format!("No {} following {}", $what, argv[i])));
            }
            i += 1;
            argv[i].clone()
        }};
    }
    while i < n {
        let a = argv[i].as_str();
        match a {
            "-i" => par.infile = file_arg!("query file"),
            "-d" => {
                let db = file_arg!("database file");
                par.db_bases.push(db);
            }
            "-o" => par.outfile = file_arg!("output file"),
            "-oa3m" => par.alnfile = file_arg!("output file"),
            "-ohhm" => par.hhmfile = file_arg!("output file"),
            "-opsi" => par.psifile = file_arg!("output file"),
            "-scores" => par.scorefile = file_arg!("file"),
            "-blasttab" => par.m8file = file_arg!("file"),
            "-atab" => par.alitabfile = file_arg!("file"),
            "-Ofas" | "-Oa2m" | "-Oa3m" => {
                par.outformat = match a {
                    "-Ofas" => 1,
                    "-Oa2m" => 2,
                    _ => 3,
                };
                par.pairwisealisfile = file_arg!("output file");
            }
            "-contxt" | "-cs" | "-context_data" => par.clusterfile = file_arg!("context file"),
            "-h" | "-help" => return Err(CliError::Help),
            "-v" => {
                if blits && (i + 1 >= n || argv[i + 1].starts_with('-')) {
                    // hhblits: "-v" without a value is ignored
                } else if let Some(v) = next!() {
                    par.v = atoi(v);
                } else {
                    return Err(CliError::Usage("-v needs a value".into()));
                }
            }
            "-n" if blits => {
                if let Some(v) = next!() {
                    par.num_rounds = atoi(v)
                }
            }
            "-p" => {
                if let Some(v) = next!() {
                    par.p = atof(v) as f32
                }
            }
            "-E" => {
                if let Some(v) = next!() {
                    par.big_e = atof(v)
                }
            }
            "-e" => {
                if let Some(v) = next!() {
                    par.e = atof(v)
                }
            }
            "-b" => {
                if let Some(v) = next!() {
                    par.b = atoi(v)
                }
            }
            "-B" => {
                if let Some(v) = next!() {
                    par.big_b = atoi(v)
                }
            }
            "-z" => {
                if let Some(v) = next!() {
                    par.z = atoi(v)
                }
            }
            "-Z" => {
                if let Some(v) = next!() {
                    par.big_z = atoi(v)
                }
            }
            "-realign_max" => {
                if let Some(v) = next!() {
                    par.realign_max = atoi(v)
                }
            }
            "-seq" => {
                if let Some(v) = next!() {
                    par.nseqdis = atoi(v)
                }
            }
            "-aliw" => {
                if let Some(v) = next!() {
                    par.aliwidth = atoi(v)
                }
            }
            "-id" => {
                if let Some(v) = next!() {
                    par.max_seqid = atoi(v)
                }
            }
            "-qid" => {
                if let Some(v) = next!() {
                    par.qid = atoi(v)
                }
            }
            "-qsc" => {
                if let Some(v) = next!() {
                    par.qsc = atof(v) as f32
                }
            }
            "-cov" => {
                if let Some(v) = next!() {
                    par.coverage = atoi(v)
                }
            }
            "-diff" => {
                if let Some(v) = next!() {
                    par.ndiff = atoi(v)
                }
            }
            "-all" | "-nodiff" => par.allseqs = true,
            "-neffmax" if blits => {
                if let Some(v) = next!() {
                    par.neffmax = atof(v) as f32
                }
            }
            "-Neff" if !blits => ignore!(format!("option {a}")),
            "-neff" | "-Neff" => {
                if let Some(v) = next!() {
                    par.neff = atof(v) as f32
                }
            }
            "-Gonnet" if !blits => par.matrix = 0,
            "-wg" => par.wg = true,
            "-pc_hhm_contxt_mode" => {
                if let Some(v) = next!() {
                    par.pc_hhm_context_engine.admix = admix_from(atoi(v))
                }
            }
            "-pc_hhm_contxt_a" => {
                if let Some(v) = next!() {
                    par.pc_hhm_context_engine.pca = atof(v)
                }
            }
            "-pc_hhm_contxt_b" => {
                if let Some(v) = next!() {
                    par.pc_hhm_context_engine.pcb = atof(v)
                }
            }
            "-pc_hhm_contxt_c" => {
                if let Some(v) = next!() {
                    par.pc_hhm_context_engine.pcc = atof(v)
                }
            }
            "-pc_prefilter_contxt_mode" if blits => {
                if let Some(v) = next!() {
                    par.pc_prefilter_context_engine.admix = admix_from(atoi(v))
                }
            }
            "-pc_prefilter_contxt_a" if blits => {
                if let Some(v) = next!() {
                    par.pc_prefilter_context_engine.pca = atof(v)
                }
            }
            "-pc_prefilter_contxt_b" if blits => {
                if let Some(v) = next!() {
                    par.pc_prefilter_context_engine.pcb = atof(v)
                }
            }
            "-pc_prefilter_contxt_c" if blits => {
                if let Some(v) = next!() {
                    par.pc_prefilter_context_engine.pcc = atof(v)
                }
            }
            "-pc_hhm_nocontxt_mode" => {
                if let Some(v) = next!() {
                    par.pc_hhm_nocontext_mode = atoi(v)
                }
            }
            "-pc_hhm_nocontxt_a" => {
                if let Some(v) = next!() {
                    par.pc_hhm_nocontext_a = atof(v) as f32
                }
            }
            "-pc_hhm_nocontxt_b" => {
                if let Some(v) = next!() {
                    par.pc_hhm_nocontext_b = atof(v) as f32
                }
            }
            "-pc_hhm_nocontxt_c" => {
                if let Some(v) = next!() {
                    par.pc_hhm_nocontext_c = atof(v) as f32
                }
            }
            "-pc_prefilter_nocontxt_mode" if blits => {
                if let Some(v) = next!() {
                    par.pc_prefilter_nocontext_mode = atoi(v)
                }
            }
            // upstream quirk: these three set the hhm no-context parameters
            "-pc_prefilter_nocontxt_a" if blits => {
                if let Some(v) = next!() {
                    par.pc_hhm_nocontext_a = atof(v) as f32
                }
            }
            "-pc_prefilter_nocontxt_b" if blits => {
                if let Some(v) = next!() {
                    par.pc_hhm_nocontext_b = atof(v) as f32
                }
            }
            "-pc_prefilter_nocontxt_c" if blits => {
                if let Some(v) = next!() {
                    par.pc_hhm_nocontext_c = atof(v) as f32
                }
            }
            "-gapb" => {
                if let Some(v) = next!() {
                    par.gapb = atof(v) as f32;
                    if par.gapb <= 0.01 {
                        par.gapb = 0.01;
                    }
                }
            }
            "-gapd" => {
                if let Some(v) = next!() {
                    par.gapd = atof(v) as f32
                }
            }
            "-gape" => {
                if let Some(v) = next!() {
                    par.gape = atof(v) as f32
                }
            }
            "-gapf" => {
                if let Some(v) = next!() {
                    par.gapf = atof(v) as f32
                }
            }
            "-gapg" => {
                if let Some(v) = next!() {
                    par.gapg = atof(v) as f32
                }
            }
            "-gaph" => {
                if let Some(v) = next!() {
                    par.gaph = atof(v) as f32
                }
            }
            "-gapi" => {
                if let Some(v) = next!() {
                    par.gapi = atof(v) as f32
                }
            }
            "-egq" => {
                if let Some(v) = next!() {
                    par.egq = atof(v) as f32
                }
            }
            "-egt" => {
                if let Some(v) = next!() {
                    par.egt = atof(v) as f32
                }
            }
            "-alphaa" if blits => {
                if let Some(v) = next!() {
                    par.alphaa = atof(v) as f32
                }
            }
            "-alphab" if blits => {
                if let Some(v) = next!() {
                    par.alphab = atof(v) as f32
                }
            }
            "-alphac" if blits => {
                if let Some(v) = next!() {
                    par.alphac = atof(v) as f32
                }
            }
            "-noprefilt" if blits => {
                par.prefilter = false;
                par.already_seen_filter = false;
            }
            "-noaddfilter" if blits => par.already_seen_filter = false,
            "-min_prefilter_hits" if blits => {
                if let Some(v) = next!() {
                    par.min_prefilter_hits = atoi(v)
                }
            }
            "-prepre_smax_thresh" if blits => {
                if let Some(v) = next!() {
                    par.preprefilter_smax_thresh = atoi(v)
                }
            }
            "-pre_evalue_thresh" if blits => {
                if let Some(v) = next!() {
                    par.prefilter_evalue_thresh = atof(v)
                }
            }
            "-pre_bitfactor" if blits => {
                if let Some(v) = next!() {
                    par.prefilter_bit_factor = atoi(v)
                }
            }
            "-pre_gap_open" if blits => {
                if let Some(v) = next!() {
                    par.prefilter_gap_open = atoi(v) as i16
                }
            }
            "-pre_gap_extend" if blits => {
                if let Some(v) = next!() {
                    par.prefilter_gap_extend = atoi(v) as i16
                }
            }
            "-pre_score_offset" if blits => {
                if let Some(v) = next!() {
                    par.prefilter_score_offset = atoi(v)
                }
            }
            "-realign_old_hits" if blits => par.realign_old_hits = true,
            "-realign" => par.realign = true,
            "-norealign" => par.realign = false,
            "-ssm" => {
                if let Some(v) = next!() {
                    par.ssm = atoi(v)
                }
            }
            "-ssw" => {
                if let Some(v) = next!() {
                    par.ssw = atof(v) as f32
                }
            }
            "-ssa" => {
                if let Some(v) = next!() {
                    par.ssa = atof(v) as f32
                }
            }
            "-maxseq" => {
                if let Some(v) = next!() {
                    par.maxseq = atoi(v)
                }
            }
            "-maxres" => {
                if let Some(v) = next!() {
                    par.maxres = atoi(v);
                    par.maxcol = 2 * par.maxres;
                }
            }
            "-shift" => {
                if let Some(v) = next!() {
                    par.shift = atof(v) as f32
                }
            }
            "-mapt" if !blits => ignore!(format!("option {a}")),
            "-mact" | "-mapt" => {
                if let Some(v) = next!() {
                    par.mact = atof(v)
                }
            }
            "-sc" => {
                if let Some(v) = next!() {
                    par.columnscore = atoi(v)
                }
            }
            "-scwin" => {
                if let Some(v) = next!() {
                    par.columnscore = 5;
                    par.half_window_size_local_aa_bg_freqs = atoi(v).max(1);
                }
            }
            "-maxmem" => {
                if let Some(v) = next!() {
                    par.maxmem = atof(v) as f32
                }
            }
            "-nocontxt" => par.nocontxt = true,
            "-csb" => {
                if let Some(v) = next!() {
                    par.csb = atof(v) as f32
                }
            }
            "-csw" => {
                if let Some(v) = next!() {
                    par.csw = atof(v) as f32
                }
            }
            "-corr" => {
                if let Some(v) = next!() {
                    par.corr = atof(v) as f32
                }
            }
            "-ovlp" => {
                if let Some(v) = next!() {
                    par.min_overlap = atoi(v)
                }
            }
            "-dbstrlen" if !blits => {
                if let Some(v) = next!() {
                    par.maxdbstrlen = atoi(v) as u32
                }
            }
            "-tags" => par.notags = false,
            "-notags" => par.notags = true,
            "-maxfilt" if blits => {
                if let Some(v) = next!() {
                    par.maxnumdb = atoi(v)
                }
            }
            "-interim_filter" if blits => {
                let v = file_arg!("filter mode");
                match v.as_str() {
                    "NONE" => par.interim_filter_full = false,
                    "FULL" => par.interim_filter_full = true,
                    _ => return Err(CliError::Usage(format!("Unknown interim filter {v}"))),
                }
            }
            "-cpu" => {
                if let Some(v) = next!() {
                    par.threads = atoi(v)
                }
            }
            "--device" | "-device" => {
                let v = file_arg!("device");
                match v.as_str() {
                    "auto" | "cuda" | "cpu" => par.device = v,
                    _ => return Err(CliError::Usage(format!("--device must be auto|cuda|cpu, got {v}"))),
                }
            }
            _ => {
                if a.starts_with("-Blosum") || (blits && a.starts_with("-BLOSUM")) {
                    match &a[7..] {
                        "30" => par.matrix = 30,
                        "40" => par.matrix = 40,
                        "50" => par.matrix = 50,
                        "62" if blits => par.matrix = 62,
                        "65" => par.matrix = 65,
                        "80" => par.matrix = 80,
                        _ => ignore!(format!("option {a}")),
                    }
                } else if a == "-M" {
                    if let Some(v) = next!() {
                        if v == "a2m" || v == "a3m" {
                            par.m = 1;
                        } else if v == "first" {
                            par.m = 3;
                        } else if v.as_bytes().first().is_some_and(|c| c.is_ascii_digit()) {
                            par.mgaps = atoi(v);
                            par.m = 2;
                        } else {
                            ignore!(format!("argument: -M {v}"));
                        }
                    }
                } else if a.starts_with("-hide_c") {
                    par.showcons = false;
                } else if a.starts_with("-hide_p") {
                    par.showpred = false;
                } else if a.starts_with("-hide_d") {
                    par.showdssp = false;
                } else if a.starts_with("-show_s") {
                    par.showconf = true;
                } else if (blits && a == "-mark") || (!blits && a.starts_with("-mark")) {
                    par.mark = true;
                } else if a.starts_with("-add_") {
                    par.cons = true;
                } else if a.starts_with("-glob") {
                    par.loc = false;
                    if par.mact > 0.35 && par.mact < 0.3502 {
                        par.mact = 0.0;
                    }
                } else if a.starts_with("-loc") {
                    par.loc = true;
                } else if a.starts_with("-alt") {
                    if let Some(v) = next!() {
                        par.altali = atoi(v)
                    }
                } else if a.starts_with("-smi") {
                    if let Some(v) = next!() {
                        par.smin = atof(v) as f32
                    }
                } else if a.starts_with("-cpu") {
                    if let Some(v) = next!() {
                        par.threads = atoi(v)
                    }
                } else if blits && a.starts_with("-premerge") {
                    if let Some(v) = next!() {
                        par.premerge = atoi(v)
                    }
                } else {
                    ignore!(format!("option {a}"));
                }
            }
        }
        i += 1;
    }
    finalize(&mut par)?;
    Ok(par)
}

/// The option-compatibility block of ProcessAllArguments.
fn finalize(par: &mut Parameters) -> Result<(), CliError> {
    if par.mode == Mode::HHmake {
        return Ok(());
    }
    if par.infile.is_empty() {
        return Err(CliError::Usage("Input file is missing! (see -i)".into()));
    }
    if par.db_bases.is_empty() {
        return Err(CliError::Usage("Database is missing! (see -d)".into()));
    }
    if par.mode == Mode::HHblits {
        if par.num_rounds < 1 {
            par.num_rounds = 1;
        } else if par.num_rounds > 8 {
            eprintln!("WARNING: Number of iterations ({}) too large => Set to 8 iterations", par.num_rounds);
            par.num_rounds = 8;
        }
        if par.pc_prefilter_context_engine.pca < 0.001 {
            par.pc_prefilter_context_engine.pca = 0.001;
        }
    }
    let showcons = par.showcons as i32;
    if par.nseqdis > MAXSEQDIS as i32 - 3 - showcons {
        par.nseqdis = MAXSEQDIS as i32 - 3 - showcons;
    }
    if par.aliwidth < 20 {
        par.aliwidth = 20;
    }
    if par.pc_hhm_context_engine.pca < 0.001 {
        par.pc_hhm_context_engine.pca = 0.001;
    }
    if par.b > par.big_b {
        par.big_b = par.b;
    }
    if par.z > par.big_z {
        par.big_z = par.z;
    }
    if par.maxmem < 1.0 {
        eprintln!("WARNING: Setting -maxmem to its minimum allowed value of 1.0");
        par.maxmem = 1.0;
    }
    if par.mact >= 1.0 {
        par.mact = 0.999;
    } else if par.mact < 0.0 {
        par.mact = 0.0;
    }
    if par.altali < 1 {
        par.altali = 1;
    }
    if par.threads < 1 {
        par.threads = 1;
    }
    if par.outfile.is_empty() {
        // checkOutput(): <infile without extension>.hhr
        let base = match par.infile.rfind('.') {
            Some(p) if !par.infile[p..].contains('/') => par.infile[..p].to_string(),
            _ => par.infile.clone(),
        };
        par.outfile = format!("{base}.hhr");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }
    #[test]
    fn c_number_semantics() {
        assert_eq!(atoi("12abc"), 12);
        assert_eq!(atoi("x"), 0);
        assert_eq!(atof("1e-3"), 1e-3);
        assert_eq!(atof("0.5x"), 0.5);
        assert_eq!(atof("Inf"), f64::INFINITY);
    }
    #[test]
    fn hhsearch_defaults_and_flags() {
        let p = parse(Mode::HHsearch, &args(&["hhsearch", "-i", "q.a3m", "-d", "db", "-cpu", "4", "-e", "0.01", "-norealign"])).unwrap();
        assert_eq!(p.threads, 4);
        assert_eq!(p.e, 0.01);
        assert!(!p.realign);
        assert!(!p.prefilter);
        assert_eq!(p.num_rounds, 1);
        assert_eq!(p.outfile, "q.hhr");
    }
    #[test]
    fn unknown_options_are_ignored_like_upstream() {
        let base = ["-i", "q.a3m", "-d", "db", "-v", "0"];
        let with = |mode, extra: &[&str]| {
            let mut v = vec![if mode == Mode::HHsearch { "hhsearch" } else { "hhblits" }];
            v.extend_from_slice(&base);
            v.extend_from_slice(extra);
            parse(mode, &args(&v)).unwrap()
        };
        // hhsearch has no -mapt/-Neff: flag and stray value are both skipped
        let p = with(Mode::HHsearch, &["-mapt", "0.5", "-Neff", "3", "-foo", "-norealign"]);
        let d = with(Mode::HHsearch, &["-norealign"]);
        assert_eq!((p.mact, p.neff, p.realign), (d.mact, d.neff, d.realign));
        assert!(!p.realign);
        assert_eq!(with(Mode::HHblits, &["-mapt", "0.5"]).mact, 0.5);
        assert_eq!(with(Mode::HHsearch, &["-Blosum62"]).matrix, d.matrix);
        assert_eq!(with(Mode::HHblits, &["-BLOSUM62"]).matrix, 62);
        let m = with(Mode::HHsearch, &["-M", "bogus"]);
        assert_eq!((m.m, m.mgaps), (d.m, d.mgaps));
    }
    #[test]
    fn hhblits_defaults() {
        let p = parse(Mode::HHblits, &args(&["hhblits", "-i", "q.a3m", "-d", "db", "-n", "3"])).unwrap();
        assert!(p.prefilter);
        assert_eq!(p.ndiff, 1000);
        assert_eq!(p.num_rounds, 3);
        assert!(p.early_stopping_filter);
    }
}
