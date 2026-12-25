use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KtrimMode {
    None,
    Right,
    Left,
    Mask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QtrimMode {
    None,
    Right,
    Left,
    Both,
    Window(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualOffset {
    Auto,
    Phred33,
    Phred64,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub in1: Option<String>,
    pub in2: Option<String>,
    pub out1: Option<String>,
    pub out2: Option<String>,
    pub outm1: Option<String>,
    pub outm2: Option<String>,
    pub outs: Option<String>,
    pub refs: Vec<String>,
    pub literals: Vec<String>,
    pub stats: Option<String>,
    pub stats_columns: usize,
    pub print_nonzero_only: bool,
    pub overwrite: bool,
    pub threads: usize,
    pub ziplevel: u32,
    pub ordered: bool,
    pub silent: bool,
    pub fastawrap: usize,
    pub to_upper: bool,
    pub trd: bool,
    pub max_reads: i64,
    pub interleaved: Option<bool>,

    // Quality encoding
    pub qin: QualOffset,
    pub qout: QualOffset,
    pub change_quality: bool,
    pub min_called_quality: u8,
    pub max_called_quality: u8,

    // K-mer parameters
    pub k: usize,
    pub mink: usize,
    pub use_short_kmers: bool,
    pub hdist: usize,
    pub hdist2: usize,
    pub qhdist: usize,
    pub qhdist2: usize,
    pub rcomp: bool,
    pub ktrim: KtrimMode,
    pub ktrim_exclusive: bool,
    pub trim_symbol: u8,
    pub kmask_lowercase: bool,
    pub mask_middle: bool,
    pub forbid_ns: bool,
    pub max_bad_kmers0: usize,
    pub min_kmer_fraction: f32,
    pub min_covered_fraction: f32,
    pub trim_pad: isize,
    pub restrict_left: usize,
    pub restrict_right: usize,
    pub qskip: usize,
    pub speed: u8,
    pub skip_r1: bool,
    pub skip_r2: bool,
    pub find_best_match: bool,

    // Pair trimming
    pub trim_pairs_evenly: bool,
    pub trim_by_overlap: bool,
    pub strict_overlap: bool,
    pub use_quality_for_overlap: bool,
    pub min_overlap: usize,
    pub min_overlap0: usize,
    pub min_insert: usize,
    pub min_insert0: usize,

    // Quality / length / force / polymer / entropy trimming & filtering
    pub qtrim: QtrimMode,
    pub trimq: f32,
    pub min_read_length: usize,
    pub max_read_length: usize,
    pub min_len_fraction: f32,
    pub min_avg_quality: f32,
    pub min_avg_quality_bases: usize,
    pub min_base_quality: u8,
    pub max_ns: i32,
    pub min_consecutive_bases: usize,
    pub force_trim_left: usize,
    pub force_trim_right: usize,
    pub force_trim_right2: usize,
    pub force_trim_modulo: usize,
    pub trim_poly_a: usize,
    pub trim_poly_g_left: usize,
    pub trim_poly_g_right: usize,
    pub filter_poly_g: usize,
    pub trim_poly_c_left: usize,
    pub trim_poly_c_right: usize,
    pub filter_poly_c: usize,
    pub min_gc: f32,
    pub max_gc: f32,
    pub use_pair_gc: bool,
    pub entropy_cutoff: f32,
    pub entropy_window: usize,
    pub entropy_k: usize,
    pub remove_if_either_bad: bool,
    pub add_trimmed_to_bad: bool,
    pub trim_failures_to_1bp: bool,
}

impl Default for Config {
    fn default() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            in1: None,
            in2: None,
            out1: None,
            out2: None,
            outm1: None,
            outm2: None,
            outs: None,
            refs: Vec::new(),
            literals: Vec::new(),
            stats: None,
            stats_columns: 3,
            print_nonzero_only: true,
            overwrite: true,
            threads: default_threads,
            ziplevel: 2,
            ordered: true,
            silent: false,
            fastawrap: 70,
            to_upper: false,
            trd: false,
            max_reads: -1,
            interleaved: None,

            qin: QualOffset::Auto,
            qout: QualOffset::Auto,
            change_quality: true,
            min_called_quality: 2,
            max_called_quality: 41,

            k: 27,
            mink: 0,
            use_short_kmers: false,
            hdist: 0,
            hdist2: usize::MAX,
            qhdist: 0,
            qhdist2: usize::MAX,
            rcomp: true,
            ktrim: KtrimMode::None,
            ktrim_exclusive: false,
            trim_symbol: b'N',
            kmask_lowercase: false,
            mask_middle: true,
            forbid_ns: false,
            max_bad_kmers0: 0,
            min_kmer_fraction: 0.0,
            min_covered_fraction: 0.0,
            trim_pad: 0,
            restrict_left: 0,
            restrict_right: 0,
            qskip: 1,
            speed: 0,
            skip_r1: false,
            skip_r2: false,
            find_best_match: false,

            trim_pairs_evenly: false,
            trim_by_overlap: false,
            strict_overlap: true,
            use_quality_for_overlap: false,
            min_overlap: 14,
            min_overlap0: 7,
            min_insert: 40,
            min_insert0: 16,

            qtrim: QtrimMode::None,
            trimq: 6.0,
            min_read_length: 10,
            max_read_length: usize::MAX,
            min_len_fraction: 0.0,
            min_avg_quality: 0.0,
            min_avg_quality_bases: 0,
            min_base_quality: 0,
            max_ns: -1,
            min_consecutive_bases: 0,
            force_trim_left: 0,
            force_trim_right: 0,
            force_trim_right2: 0,
            force_trim_modulo: 0,
            trim_poly_a: 0,
            trim_poly_g_left: 0,
            trim_poly_g_right: 0,
            filter_poly_g: 0,
            trim_poly_c_left: 0,
            trim_poly_c_right: 0,
            filter_poly_c: 0,
            min_gc: 0.0,
            max_gc: 1.0,
            use_pair_gc: true,
            entropy_cutoff: -1.0,
            entropy_window: 50,
            entropy_k: 5,
            remove_if_either_bad: true,
            add_trimmed_to_bad: true,
            trim_failures_to_1bp: false,
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub enum CliAction {
    Run(Config),
    Help,
    Version,
    Info,
}

fn parse_bool(val: Option<&str>) -> Result<bool, String> {
    match val {
        None => Ok(true),
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "t" | "true" | "1" | "yes" | "y" => Ok(true),
            "f" | "false" | "0" | "no" | "n" => Ok(false),
            _ => Err(format!("Invalid boolean value: '{}'", s)),
        },
    }
}

fn parse_usize_kmg(s: &str) -> Result<usize, String> {
    let lower = s.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return Err("Empty numeric value".to_string());
    }
    let (num_str, mult) = if let Some(prefix) = lower.strip_suffix('k') {
        (prefix, 1_000usize)
    } else if let Some(prefix) = lower.strip_suffix('m') {
        (prefix, 1_000_000usize)
    } else if let Some(prefix) = lower.strip_suffix('g') {
        (prefix, 1_000_000_000usize)
    } else {
        (lower.as_str(), 1usize)
    };
    let v: f64 = num_str
        .parse()
        .map_err(|_| format!("Invalid integer value: '{}'", s))?;
    if v < 0.0 {
        return Err(format!("Expected non-negative value, got '{}'", s));
    }
    Ok((v * (mult as f64)).round() as usize)
}

fn parse_i64_kmg(s: &str) -> Result<i64, String> {
    let lower = s.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix('-') {
        return Ok(-(parse_usize_kmg(rest)? as i64));
    }
    Ok(parse_usize_kmg(&lower)? as i64)
}

fn is_jvm_passthrough(arg: &str) -> bool {
    arg.starts_with("-Xmx")
        || arg.starts_with("-Xms")
        || arg.starts_with("-Xss")
        || arg.starts_with("-XX:")
        || arg.starts_with("-D")
        || arg == "-da"
        || arg == "-ea"
        || arg == "-eoom"
        || arg == "-server"
        || arg == "-client"
}

fn expand_hash_pair(path: &str, check_exists: bool) -> (String, Option<String>) {
    if let Some(pos) = path.rfind('#') {
        if !check_exists || !Path::new(path).exists() {
            let a = &path[..pos];
            let b = &path[pos + 1..];
            return (format!("{}1{}", a, b), Some(format!("{}2{}", a, b)));
        }
    }
    (path.to_string(), None)
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<CliAction, String> {
    let raw: Vec<String> = args.into_iter().collect();
    if raw.is_empty() {
        return Ok(CliAction::Help);
    }

    let mut cfg = Config::default();
    let mut forbid_ns_explicit = false;
    let mut mask_middle_explicit: Option<bool> = None;
    let mut mink_raw: i32 = -1;
    let mut minoverlap_override: i32 = -1;
    let mut mininsert_override: i32 = -1;

    for arg in &raw {
        if arg == "-h" || arg == "--help" || arg == "help" {
            return Ok(CliAction::Help);
        }
        if arg == "-v" || arg == "--version" || arg == "version" {
            return Ok(CliAction::Version);
        }
        if arg == "--info" {
            return Ok(CliAction::Info);
        }
        if is_jvm_passthrough(arg) {
            continue;
        }
        // Handle BBTools positional-style or key=value args
        let (k_raw, v_opt) = match arg.split_once('=') {
            Some((a, b)) => (a, Some(b)),
            None => (arg.as_str(), None),
        };
        let key = k_raw.to_ascii_lowercase();

        match key.as_str() {
            "in" | "in1" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        cfg.in1 = Some(v.to_string());
                    }
                }
            }
            "in2" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        cfg.in2 = Some(v.to_string());
                    }
                }
            }
            "out" | "out1" | "outu" | "outu1" | "outnonmatch" | "outnonmatch1" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        cfg.out1 = Some(v.to_string());
                    }
                }
            }
            "out2" | "outu2" | "outnonmatch2" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        cfg.out2 = Some(v.to_string());
                    }
                }
            }
            "outm" | "outm1" | "outb" | "outb1" | "outbad" | "outbad1" | "outmatch"
            | "outmatch1" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        cfg.outm1 = Some(v.to_string());
                    }
                }
            }
            "outm2" | "outb2" | "outbad2" | "outmatch2" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        cfg.outm2 = Some(v.to_string());
                    }
                }
            }
            "outs" | "outsingle" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        cfg.outs = Some(v.to_string());
                    }
                }
            }
            "ref" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        for part in v.split(',') {
                            if !part.is_empty() {
                                cfg.refs.push(part.to_string());
                            }
                        }
                    }
                }
            }
            "literal" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        for part in v.split(',') {
                            if !part.is_empty() {
                                cfg.literals.push(part.to_string());
                            }
                        }
                    }
                }
            }
            "stats" | "scafstats" => {
                if let Some(v) = v_opt {
                    if !v.is_empty() && !v.eq_ignore_ascii_case("null") {
                        cfg.stats = Some(v.to_string());
                    }
                }
            }
            "statscolumns" | "cols" => {
                let v = v_opt.ok_or("Missing value for statscolumns")?;
                cfg.stats_columns = v.parse().map_err(|_| format!("Invalid statscolumns: {}", v))?;
            }
            "nzo" | "nonzeroonly" => {
                cfg.print_nonzero_only = parse_bool(v_opt)?;
            }
            "overwrite" | "ow" => {
                cfg.overwrite = parse_bool(v_opt)?;
            }
            "t" | "threads" => {
                if let Some(v) = v_opt {
                    if !v.eq_ignore_ascii_case("auto") {
                        let t: usize = v.parse().map_err(|_| format!("Invalid threads: {}", v))?;
                        if t == 0 {
                            return Err("threads must be >= 1".to_string());
                        }
                        cfg.threads = t;
                    }
                }
            }
            "ziplevel" | "zl" => {
                let v = v_opt.ok_or("Missing value for ziplevel")?;
                let zl: u32 = v.parse().map_err(|_| format!("Invalid ziplevel: {}", v))?;
                cfg.ziplevel = zl.clamp(1, 9);
            }
            "ordered" => {
                cfg.ordered = parse_bool(v_opt)?;
            }
            "silent" => {
                cfg.silent = parse_bool(v_opt)?;
            }
            "showspeed" | "ss" | "pigz" | "unpigz" | "prealloc" => {
                // Accepted for drop-in CLI compatibility
            }
            "fastawrap" | "wrap" => {
                let v = v_opt.ok_or("Missing value for fastawrap")?;
                cfg.fastawrap = v.parse().map_err(|_| format!("Invalid fastawrap: {}", v))?;
            }
            "touppercase" | "tuc" => {
                cfg.to_upper = parse_bool(v_opt)?;
            }
            "trd" | "trimreaddescription" | "trimreaddescriptions" => {
                cfg.trd = parse_bool(v_opt)?;
            }
            "reads" => {
                let v = v_opt.ok_or("Missing value for reads")?;
                cfg.max_reads = parse_i64_kmg(v)?;
            }
            "interleaved" | "int" => {
                if let Some(v) = v_opt {
                    if !v.eq_ignore_ascii_case("auto") {
                        cfg.interleaved = Some(parse_bool(Some(v))?);
                    }
                }
            }
            "qin" => {
                let v = v_opt.ok_or("Missing value for qin")?;
                cfg.qin = match v.to_ascii_lowercase().as_str() {
                    "auto" => QualOffset::Auto,
                    "33" => QualOffset::Phred33,
                    "64" => QualOffset::Phred64,
                    _ => return Err(format!("Invalid qin: {}", v)),
                };
            }
            "qout" => {
                let v = v_opt.ok_or("Missing value for qout")?;
                cfg.qout = match v.to_ascii_lowercase().as_str() {
                    "auto" => QualOffset::Auto,
                    "33" => QualOffset::Phred33,
                    "64" => QualOffset::Phred64,
                    _ => return Err(format!("Invalid qout: {}", v)),
                };
            }
            "changequality" | "cq" => {
                cfg.change_quality = parse_bool(v_opt)?;
            }
            "mincalledquality" | "minq" => {
                let v = v_opt.ok_or("Missing value for mincalledquality")?;
                cfg.min_called_quality = v.parse().map_err(|_| format!("Invalid minq: {}", v))?;
            }
            "maxcalledquality" | "maxq" => {
                let v = v_opt.ok_or("Missing value for maxcalledquality")?;
                cfg.max_called_quality = v.parse().map_err(|_| format!("Invalid maxq: {}", v))?;
            }
            "k" => {
                let v = v_opt.ok_or("Missing value for k")?;
                let k: usize = v.parse().map_err(|_| format!("Invalid k: {}", v))?;
                if k == 0 || k > 31 {
                    return Err(format!("k must be between 1 and 31 (got {})", k));
                }
                cfg.k = k;
            }
            "mink" | "kmin" => {
                let v = v_opt.ok_or("Missing value for mink")?;
                mink_raw = v.parse().map_err(|_| format!("Invalid mink: {}", v))?;
            }
            "hdist" | "hammingdistance" => {
                let v = v_opt.ok_or("Missing value for hdist")?;
                cfg.hdist = v.parse().map_err(|_| format!("Invalid hdist: {}", v))?;
                if cfg.hdist > 2 {
                    return Err(format!("hdist={} unsupported (max 2)", cfg.hdist));
                }
            }
            "hdist2" | "hammingdistance2" => {
                let v = v_opt.ok_or("Missing value for hdist2")?;
                cfg.hdist2 = v.parse().map_err(|_| format!("Invalid hdist2: {}", v))?;
                if cfg.hdist2 > 2 {
                    return Err(format!("hdist2={} unsupported (max 2)", cfg.hdist2));
                }
            }
            "qhdist" | "queryhammingdistance" => {
                let v = v_opt.ok_or("Missing value for qhdist")?;
                cfg.qhdist = v.parse().map_err(|_| format!("Invalid qhdist: {}", v))?;
                if cfg.qhdist > 2 {
                    return Err(format!("qhdist={} unsupported (max 2)", cfg.qhdist));
                }
            }
            "qhdist2" | "queryhammingdistance2" => {
                let v = v_opt.ok_or("Missing value for qhdist2")?;
                cfg.qhdist2 = v.parse().map_err(|_| format!("Invalid qhdist2: {}", v))?;
            }
            "rcomp" => {
                cfg.rcomp = parse_bool(v_opt)?;
            }
            "ktrim" => {
                let v = v_opt.unwrap_or("r").to_ascii_lowercase();
                cfg.ktrim = match v.as_str() {
                    "r" | "right" => KtrimMode::Right,
                    "l" | "left" => KtrimMode::Left,
                    "n" => KtrimMode::Mask,
                    "f" | "false" | "none" => KtrimMode::None,
                    _ => return Err(format!("Invalid ktrim value: {}", v)),
                };
            }
            "ktrimright" => {
                cfg.ktrim = if parse_bool(v_opt)? {
                    KtrimMode::Right
                } else {
                    KtrimMode::None
                };
            }
            "ktrimleft" => {
                cfg.ktrim = if parse_bool(v_opt)? {
                    KtrimMode::Left
                } else {
                    KtrimMode::None
                };
            }
            "ktrimexclusive" => {
                cfg.ktrim_exclusive = parse_bool(v_opt)?;
            }
            "kmask" => {
                if let Some(v) = v_opt {
                    let lo = v.to_ascii_lowercase();
                    if lo == "f" || lo == "false" {
                        cfg.ktrim = KtrimMode::None;
                    } else if lo == "lc" || lo == "lowercase" {
                        cfg.ktrim = KtrimMode::Mask;
                        cfg.kmask_lowercase = true;
                    } else if v.len() == 1 {
                        cfg.ktrim = KtrimMode::Mask;
                        cfg.trim_symbol = v.as_bytes()[0];
                    } else if lo == "t" || lo == "true" {
                        cfg.ktrim = KtrimMode::Mask;
                        cfg.trim_symbol = b'N';
                    } else {
                        return Err(format!("Invalid kmask value: {}", v));
                    }
                }
            }
            "mm" | "maskmiddle" => {
                mask_middle_explicit = Some(parse_bool(v_opt)?);
            }
            "forbidn" | "fn" => {
                cfg.forbid_ns = parse_bool(v_opt)?;
                forbid_ns_explicit = true;
            }
            "minkmerhits" | "mkh" | "minhits" => {
                let v = v_opt.ok_or("Missing value for minkmerhits")?;
                let mkh: usize = v.parse().map_err(|_| format!("Invalid minkmerhits: {}", v))?;
                cfg.max_bad_kmers0 = mkh.saturating_sub(1);
            }
            "minkmerfraction" | "mkf" | "minfraction" => {
                let v = v_opt.ok_or("Missing value for mkf")?;
                cfg.min_kmer_fraction = v.parse().map_err(|_| format!("Invalid mkf: {}", v))?;
            }
            "mincoveredfraction" | "mcf" => {
                let v = v_opt.ok_or("Missing value for mcf")?;
                cfg.min_covered_fraction = v.parse().map_err(|_| format!("Invalid mcf: {}", v))?;
            }
            "tp" | "trimpad" => {
                let v = v_opt.ok_or("Missing value for trimpad")?;
                cfg.trim_pad = v.parse().map_err(|_| format!("Invalid trimpad: {}", v))?;
            }
            "restrictleft" => {
                let v = v_opt.ok_or("Missing value for restrictleft")?;
                cfg.restrict_left = v.parse().map_err(|_| format!("Invalid restrictleft: {}", v))?;
            }
            "restrictright" => {
                let v = v_opt.ok_or("Missing value for restrictright")?;
                cfg.restrict_right = v.parse().map_err(|_| format!("Invalid restrictright: {}", v))?;
            }
            "qskip" => {
                let v = v_opt.ok_or("Missing value for qskip")?;
                cfg.qskip = v.parse().map_err(|_| format!("Invalid qskip: {}", v))?;
                if cfg.qskip == 0 {
                    cfg.qskip = 1;
                }
            }
            "speed" => {
                let v = v_opt.ok_or("Missing value for speed")?;
                cfg.speed = v.parse().map_err(|_| format!("Invalid speed: {}", v))?;
            }
            "skipr1" => cfg.skip_r1 = parse_bool(v_opt)?,
            "skipr2" => cfg.skip_r2 = parse_bool(v_opt)?,
            "findbestmatch" | "fbm" => cfg.find_best_match = parse_bool(v_opt)?,

            "tpe" | "tbe" | "trimpairsevenly" => {
                cfg.trim_pairs_evenly = parse_bool(v_opt)?;
            }
            "tbo" | "trimbyoverlap" => {
                cfg.trim_by_overlap = parse_bool(v_opt)?;
            }
            "strictoverlap" => {
                cfg.strict_overlap = parse_bool(v_opt)?;
            }
            "usequalityforoverlap" => {
                cfg.use_quality_for_overlap = parse_bool(v_opt)?;
            }
            "minoverlap" => {
                let v = v_opt.ok_or("Missing value for minoverlap")?;
                minoverlap_override = v.parse().map_err(|_| format!("Invalid minoverlap: {}", v))?;
            }
            "mininsert" => {
                let v = v_opt.ok_or("Missing value for mininsert")?;
                mininsert_override = v.parse().map_err(|_| format!("Invalid mininsert: {}", v))?;
            }

            "qtrim" => {
                let v = v_opt.unwrap_or("rl").to_ascii_lowercase();
                cfg.qtrim = if v == "f" || v == "false" {
                    QtrimMode::None
                } else if v == "r" || v == "right" {
                    QtrimMode::Right
                } else if v == "l" || v == "left" {
                    QtrimMode::Left
                } else if v == "rl" || v == "lr" || v == "both" || v == "t" || v == "true" {
                    QtrimMode::Both
                } else if v == "w" || v == "window" {
                    QtrimMode::Window(4)
                } else if let Some(rest) = v.strip_prefix("w,").or_else(|| v.strip_prefix("window,")) {
                    let w: usize = rest.parse().map_err(|_| format!("Invalid qtrim window: {}", v))?;
                    QtrimMode::Window(w.max(1))
                } else {
                    return Err(format!("Invalid qtrim value: {}", v));
                };
            }
            "trimq" | "trimquality" => {
                let v = v_opt.ok_or("Missing value for trimq")?;
                cfg.trimq = v.parse().map_err(|_| format!("Invalid trimq: {}", v))?;
            }
            "minlen" | "minlength" | "ml" => {
                let v = v_opt.ok_or("Missing value for minlen")?;
                cfg.min_read_length = parse_usize_kmg(v)?;
            }
            "maxlen" | "maxlength" => {
                let v = v_opt.ok_or("Missing value for maxlen")?;
                cfg.max_read_length = parse_usize_kmg(v)?;
            }
            "mlf" | "minlengthfraction" => {
                let v = v_opt.ok_or("Missing value for mlf")?;
                cfg.min_len_fraction = v.parse().map_err(|_| format!("Invalid mlf: {}", v))?;
            }
            "minavgquality" | "maq" => {
                let v = v_opt.ok_or("Missing value for maq")?;
                cfg.min_avg_quality = v.parse().map_err(|_| format!("Invalid maq: {}", v))?;
            }
            "maqb" => {
                let v = v_opt.ok_or("Missing value for maqb")?;
                cfg.min_avg_quality_bases = v.parse().map_err(|_| format!("Invalid maqb: {}", v))?;
            }
            "minbasequality" | "mbq" => {
                let v = v_opt.ok_or("Missing value for mbq")?;
                cfg.min_base_quality = v.parse().map_err(|_| format!("Invalid mbq: {}", v))?;
            }
            "maxns" => {
                let v = v_opt.ok_or("Missing value for maxns")?;
                cfg.max_ns = v.parse().map_err(|_| format!("Invalid maxns: {}", v))?;
            }
            "mcb" | "minconsecutivebases" => {
                let v = v_opt.ok_or("Missing value for mcb")?;
                cfg.min_consecutive_bases = v.parse().map_err(|_| format!("Invalid mcb: {}", v))?;
            }
            "ftl" | "forcetrimleft" => {
                let v = v_opt.ok_or("Missing value for ftl")?;
                cfg.force_trim_left = v.parse().map_err(|_| format!("Invalid ftl: {}", v))?;
            }
            "ftr" | "forcetrimright" => {
                let v = v_opt.ok_or("Missing value for ftr")?;
                cfg.force_trim_right = v.parse().map_err(|_| format!("Invalid ftr: {}", v))?;
            }
            "ftr2" | "forcetrimright2" => {
                let v = v_opt.ok_or("Missing value for ftr2")?;
                cfg.force_trim_right2 = v.parse().map_err(|_| format!("Invalid ftr2: {}", v))?;
            }
            "ftm" | "forcetrimmod" | "forcetrimmodulo" => {
                let v = v_opt.ok_or("Missing value for ftm")?;
                cfg.force_trim_modulo = v.parse().map_err(|_| format!("Invalid ftm: {}", v))?;
            }
            "trimpolya" => {
                let v = v_opt.ok_or("Missing value for trimpolya")?;
                cfg.trim_poly_a = v.parse().map_err(|_| format!("Invalid trimpolya: {}", v))?;
            }
            "trimpolyg" => {
                let v = v_opt.ok_or("Missing value for trimpolyg")?;
                let n: usize = v.parse().map_err(|_| format!("Invalid trimpolyg: {}", v))?;
                cfg.trim_poly_g_left = n;
                cfg.trim_poly_g_right = n;
            }
            "trimpolygleft" => {
                let v = v_opt.ok_or("Missing value for trimpolygleft")?;
                cfg.trim_poly_g_left = v.parse().map_err(|_| format!("Invalid trimpolygleft: {}", v))?;
            }
            "trimpolygright" => {
                let v = v_opt.ok_or("Missing value for trimpolygright")?;
                cfg.trim_poly_g_right = v.parse().map_err(|_| format!("Invalid trimpolygright: {}", v))?;
            }
            "filterpolyg" => {
                let v = v_opt.ok_or("Missing value for filterpolyg")?;
                cfg.filter_poly_g = v.parse().map_err(|_| format!("Invalid filterpolyg: {}", v))?;
            }
            "trimpolyc" => {
                let v = v_opt.ok_or("Missing value for trimpolyc")?;
                let n: usize = v.parse().map_err(|_| format!("Invalid trimpolyc: {}", v))?;
                cfg.trim_poly_c_left = n;
                cfg.trim_poly_c_right = n;
            }
            "trimpolycleft" => {
                let v = v_opt.ok_or("Missing value for trimpolycleft")?;
                cfg.trim_poly_c_left = v.parse().map_err(|_| format!("Invalid trimpolycleft: {}", v))?;
            }
            "trimpolycright" => {
                let v = v_opt.ok_or("Missing value for trimpolycright")?;
                cfg.trim_poly_c_right = v.parse().map_err(|_| format!("Invalid trimpolycright: {}", v))?;
            }
            "filterpolyc" => {
                let v = v_opt.ok_or("Missing value for filterpolyc")?;
                cfg.filter_poly_c = v.parse().map_err(|_| format!("Invalid filterpolyc: {}", v))?;
            }
            "mingc" => {
                let v = v_opt.ok_or("Missing value for mingc")?;
                cfg.min_gc = v.parse().map_err(|_| format!("Invalid mingc: {}", v))?;
            }
            "maxgc" => {
                let v = v_opt.ok_or("Missing value for maxgc")?;
                cfg.max_gc = v.parse().map_err(|_| format!("Invalid maxgc: {}", v))?;
            }
            "gcpairs" => {
                cfg.use_pair_gc = parse_bool(v_opt)?;
            }
            "entropy" | "minentropy" | "entropyfilter" => {
                let v = v_opt.ok_or("Missing value for entropy")?;
                cfg.entropy_cutoff = v.parse().map_err(|_| format!("Invalid entropy: {}", v))?;
            }
            "entropywindow" => {
                let v = v_opt.ok_or("Missing value for entropywindow")?;
                cfg.entropy_window = v.parse().map_err(|_| format!("Invalid entropywindow: {}", v))?;
            }
            "entropyk" => {
                let v = v_opt.ok_or("Missing value for entropyk")?;
                cfg.entropy_k = v.parse().map_err(|_| format!("Invalid entropyk: {}", v))?;
            }
            "rieb" | "removeifeitherbad" => {
                cfg.remove_if_either_bad = parse_bool(v_opt)?;
            }
            "ottm" | "outputtrimmedtomatch" => {
                cfg.add_trimmed_to_bad = parse_bool(v_opt)?;
            }
            "trimfailures" => {
                cfg.trim_failures_to_1bp = parse_bool(v_opt)?;
            }
            _ => {
                // Allow positional first file if no '=' and file exists
                if v_opt.is_none() && cfg.in1.is_none() && Path::new(arg).exists() {
                    cfg.in1 = Some(arg.clone());
                } else {
                    return Err(format!("Unknown parameter: {}", arg));
                }
            }
        }
    }

    // Post-process interdependent defaults exactly as BBDuk 38.94 does
    if cfg.hdist2 == usize::MAX {
        cfg.hdist2 = cfg.hdist;
    }
    if cfg.qhdist2 == usize::MAX {
        cfg.qhdist2 = cfg.qhdist;
    }
    if !forbid_ns_explicit {
        cfg.forbid_ns = cfg.hdist < 1;
    } else {
        cfg.forbid_ns = cfg.forbid_ns || cfg.hdist < 1;
    }

    if mink_raw > 0 && (mink_raw as usize) < cfg.k {
        cfg.use_short_kmers = true;
        cfg.mink = mink_raw as usize;
    } else {
        cfg.use_short_kmers = false;
        cfg.mink = if mink_raw < 1 { 6 } else { mink_raw as usize }.min(cfg.k);
    }

    cfg.mask_middle = mask_middle_explicit.unwrap_or(true);
    if cfg.use_short_kmers {
        cfg.mask_middle = false;
    }
    if cfg.use_short_kmers && cfg.ktrim == KtrimMode::None {
        return Err("Setting mink also requires setting a ktrim mode (e.g. ktrim=r or ktrim=l)".to_string());
    }

    if minoverlap_override >= 0 {
        cfg.min_overlap = (minoverlap_override as usize).max(1);
        cfg.min_overlap0 = cfg.min_overlap0.min(cfg.min_overlap);
    }
    if mininsert_override >= 0 {
        cfg.min_insert = (mininsert_override as usize).max(1);
        cfg.min_insert0 = cfg.min_insert0.min(cfg.min_insert);
    }
    if cfg.trim_failures_to_1bp {
        cfg.remove_if_either_bad = false;
    }

    // Expand '#' pair templates
    if let Some(ref p1) = cfg.in1.clone() {
        if cfg.in2.is_none() {
            let (a, b) = expand_hash_pair(p1, true);
            cfg.in1 = Some(a);
            if b.is_some() {
                cfg.in2 = b;
            }
        }
    }
    if let Some(ref p1) = cfg.out1.clone() {
        if cfg.out2.is_none() {
            let (a, b) = expand_hash_pair(p1, false);
            cfg.out1 = Some(a);
            if b.is_some() {
                cfg.out2 = b;
            }
        }
    }
    if let Some(ref p1) = cfg.outm1.clone() {
        if cfg.outm2.is_none() {
            let (a, b) = expand_hash_pair(p1, false);
            cfg.outm1 = Some(a);
            if b.is_some() {
                cfg.outm2 = b;
            }
        }
    }

    if cfg.in1.is_none() {
        return Err("Error - at least one input file (in=<file>) is required.".to_string());
    }

    Ok(CliAction::Run(cfg))
}

pub fn print_help() {
    eprintln!(
        "bbduk-fast v0.2.0 (clean-room Rust + C11 SIMD acceleration of BBDuk / BBTools 38.94)\n\
         \n\
         Usage: bbduk.sh in=<file> [in2=<file>] out=<file> [out2=<file>] [ref=<a.fa,b.fa>] [options]\n\
         \n\
         I/O parameters:\n\
           in=<file>           Primary input FASTQ/FASTA (plain, .gz, or stdin.fq / stdin.fq.gz)\n\
           in2=<file>          Second read file for paired-end input\n\
           out=<file>          Clean / passing output (or stdout.fq / stdout.fq.gz)\n\
           out2=<file>         Second read output for paired-end\n\
           outm=<file>         Matched / failed output\n\
           outm2=<file>        Second read matched output\n\
           outs=<file>         Singleton output when one mate passes and the other fails\n\
           ref=<f1,f2>         Comma-delimited reference FASTA/FASTQ files\n\
           literal=<s1,s2>     Comma-delimited literal reference sequences\n\
           stats=<file>        Per-scaffold match statistics TSV\n\
           overwrite=t|f       Allow overwriting existing outputs (default: t)\n\
           t=<n> / threads=<n> Worker threads (default: logical CPUs)\n\
           ziplevel=<1-9>      Gzip compression level (default: 2)\n\
           -Xmx*, -Xms*, -da, -ea, -eoom  Accepted and ignored for drop-in CLI compatibility\n\
         \n\
         K-mer trimming & filtering:\n\
           k=<1-31>            K-mer length (default: 27)\n\
           mink=<int>          Tip k-mer length for ktrim (default: 0, disabled)\n\
           hdist=<0-2>         Reference Hamming distance (default: 0)\n\
           hdist2=<0-2>        Tip k-mer Hamming distance (default: hdist)\n\
           rcomp=t|f           Search reverse complements (default: t)\n\
           ktrim=f|r|l|n       Trim right (r), left (l), mask (n), or filter (f) (default: f)\n\
           minkmerhits=<int>   Minimum matching kmers in kfilter mode (mkh, default: 1)\n\
           mkf=<float>         Minimum kmer match fraction (default: 0)\n\
           mm=t|f              Mask middle base (default: t; auto-disabled with mink)\n\
           forbidn=t|f         Forbid matching read kmers containing N (default: f if hdist>0)\n\
           tpe=t|f             Trim paired reads evenly after right ktrim (default: f)\n\
           tbo=t|f             Trim adapters by paired read overlap (default: f)\n\
         \n\
         Quality, length, polymer & complexity:\n\
           qtrim=f|r|l|rl|w    Quality trim ends (Mott algorithm) or window (default: f)\n\
           trimq=<float>       Quality trim threshold (default: 6)\n\
           qin=33|64|auto      Input quality offset (default: auto)\n\
           qout=33|64|auto     Output quality offset (default: auto)\n\
           minlen=<int>        Minimum read length after trimming (ml, default: 10)\n\
           maxlen=<int>        Maximum read length after trimming\n\
           maq=<float>         Minimum average quality after trimming (default: 0)\n\
           maxns=<int>         Maximum N count after trimming (-1 disabled)\n\
           ftl=<int>           Force trim left before 0-based position\n\
           ftr=<int>           Force trim right after 0-based position\n\
           ftr2=<int>          Force trim this many bases from right end\n\
           ftm=<int>           Right-trim length modulo this number\n\
           trimpolyg=<int>     Trim poly-G prefixes/tails of at least this length\n\
           trimpolya=<int>     Trim poly-A/T ends of at least this length\n\
           entropy=<float>     Minimum Shannon k-mer entropy filter (0..1, -1 disabled)\n\
           entropywindow=<int> Entropy window length (default: 50)\n\
           entropyk=<int>      Entropy k-mer length (default: 5)\n"
    );
}
