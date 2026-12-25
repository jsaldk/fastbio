use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QTrimMode {
    None,
    Right,
    Left,
    Both,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub in1: Option<PathBuf>,
    pub in2: Option<PathBuf>,
    pub interleaved_in: bool,
    pub out: Option<PathBuf>,
    pub outu1: Option<PathBuf>,
    pub outu2: Option<PathBuf>,
    pub interleaved_outu: bool,
    pub outadapter: Option<PathBuf>,
    pub ihist: Option<PathBuf>,
    pub showhiststats: bool,

    pub threads: usize,
    pub ordered: bool,
    pub overwrite: bool,
    pub ziplevel: u32,
    pub reads_limit: Option<u64>,

    pub ratio_mode: bool,
    pub flat_mode: bool,
    pub fast_mode: bool,
    pub require_both: bool,

    pub min_overlap: i32,
    pub min_overlap0: i32,
    pub min_insert: i32,
    pub min_insert0: i32,

    pub max_mismatches: i32,
    pub margin: i32,

    pub max_ratio: f32,
    pub ratio_margin: f32,
    pub ratio_offset: f32,
    pub min_second_ratio: f32,
    pub efilter: f32,
    pub efilter_offset: f32,
    pub pfilter: f32,

    pub min_q: u8,
    pub max_q: u8,
    pub entropy_enabled: bool,
    pub min_entropy: i32,

    pub qtrim: QTrimMode,
    pub trimq: f32,
    pub maq: f32,

    pub adapter1: Option<Vec<u8>>,
    pub adapter2: Option<Vec<u8>>,
}

impl Default for Config {
    fn default() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16);
        Self {
            in1: None,
            in2: None,
            interleaved_in: false,
            out: None,
            outu1: None,
            outu2: None,
            interleaved_outu: false,
            outadapter: None,
            ihist: None,
            showhiststats: true,

            threads: default_threads,
            ordered: true,
            overwrite: true,
            ziplevel: 2,
            reads_limit: None,

            ratio_mode: true,
            flat_mode: false,
            fast_mode: false,
            require_both: false,

            min_overlap: 12,
            min_overlap0: 10,
            min_insert: 35,
            min_insert0: 20,

            max_mismatches: 3,
            margin: 2,

            max_ratio: 0.09,
            ratio_margin: 5.0,
            ratio_offset: 0.55,
            min_second_ratio: 0.10,
            efilter: 6.0,
            efilter_offset: 0.05,
            pfilter: 0.00004,

            min_q: 10,
            max_q: 41,
            entropy_enabled: true,
            min_entropy: 56,

            qtrim: QTrimMode::None,
            trimq: 6.0,
            maq: 0.0,

            adapter1: None,
            adapter2: None,
        }
    }
}

pub enum CliAction {
    Run(Box<Config>),
    PrintHelp,
    PrintVersion,
    PrintInfo,
}

pub fn usage_text() -> &'static str {
    concat!(
        "bbmerge-fast v",
        env!("CARGO_PKG_VERSION"),
        " - SIMD-accelerated paired-end read merger\n",
        "Usage: bbmerge-fast in1=<r1.fq[.gz]> in2=<r2.fq[.gz]> out=<merged.fq[.gz]> [options]\n",
        "  in=<interleaved.fq[.gz]>   Interleaved paired-end input\n",
        "  outu=<fq> / outu1= outu2=  Unmerged read outputs\n",
        "  ihist=<tsv>                Insert-size histogram output (showhiststats=t|f)\n",
        "  outadapter=<fa>            Inferred read-through adapter consensus FASTA\n",
        "  t=<N> / threads=<N>        Worker thread count (ordered=t|f, ziplevel=1..9)\n",
        "  Presets: strict=t verystrict=t ultrastrict=t maxstrict=t\n",
        "           loose=t veryloose=t maxloose=t fast=t flatmode=t ratiomode=t\n",
        "  Thresholds: minoverlap= minoverlap0= mininsert= mininsert0= mismatches=\n",
        "              margin= maxratio= ratiomargin= ratiooffset= efilter= pfilter=\n",
        "  Quality/Trim: minq= maxq= entropy= qtrim=r|l|rl|f trimq= maq=\n",
        "  Adapters: adapter1=<seq> adapter2=<seq>  Limit: reads=<N>  ow=t|f\n",
        "  Info: -h/--help  -v/--version  --info\n"
    )
}

fn parse_bool(val: &str, flag: &str) -> Result<bool, String> {
    match val.to_ascii_lowercase().as_str() {
        "t" | "true" | "1" | "yes" | "y" => Ok(true),
        "f" | "false" | "0" | "no" | "n" => Ok(false),
        _ => Err(format!("invalid boolean for {flag}: {val}")),
    }
}

fn parse_qtrim(val: &str) -> Result<QTrimMode, String> {
    match val.to_ascii_lowercase().as_str() {
        "f" | "false" | "0" | "none" => Ok(QTrimMode::None),
        "r" | "right" => Ok(QTrimMode::Right),
        "l" | "left" => Ok(QTrimMode::Left),
        "rl" | "lr" | "both" | "t" | "true" => Ok(QTrimMode::Both),
        _ => Err(format!("invalid qtrim mode: {val}")),
    }
}

#[derive(Default)]
struct Overrides {
    min_overlap: Option<i32>,
    min_overlap0: Option<i32>,
    min_insert: Option<i32>,
    min_insert0: Option<i32>,
    max_mismatches: Option<i32>,
    margin: Option<i32>,
    max_ratio: Option<f32>,
    ratio_margin: Option<f32>,
    ratio_offset: Option<f32>,
    efilter: Option<f32>,
    pfilter: Option<f32>,
    ratio_mode: Option<bool>,
    flat_mode: Option<bool>,
    min_entropy: Option<i32>,
    qtrim: Option<QTrimMode>,
    trimq: Option<f32>,
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<CliAction, String> {
    let raw: Vec<String> = args.into_iter().collect();
    if raw.is_empty() {
        return Ok(CliAction::PrintHelp);
    }

    let mut cfg = Config::default();
    let mut ov = Overrides::default();
    let mut preset: Option<&'static str> = None;

    for arg in raw {
        if arg == "-h" || arg == "--help" || arg == "help" {
            return Ok(CliAction::PrintHelp);
        }
        if arg == "-v" || arg == "--version" || arg == "version" {
            return Ok(CliAction::PrintVersion);
        }
        if arg == "--info" {
            return Ok(CliAction::PrintInfo);
        }
        // Gracefully ignore harmless JVM flags
        if arg.starts_with("-Xmx")
            || arg.starts_with("-Xms")
            || arg.starts_with("-Xss")
            || arg.starts_with("-XX:")
            || arg.starts_with("-D")
            || arg == "-da"
            || arg == "-ea"
            || arg == "-eoom"
            || arg == "eoom"
        {
            continue;
        }

        let (key_raw, val_opt) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (arg.as_str(), None),
        };
        let key = key_raw.to_ascii_lowercase();
        let val = val_opt.unwrap_or("t");

        match key.as_str() {
            "in" => {
                if val.is_empty() || val.eq_ignore_ascii_case("null") {
                    cfg.in1 = None;
                } else {
                    cfg.in1 = Some(PathBuf::from(val));
                }
            }
            "in1" => {
                if val.is_empty() || val.eq_ignore_ascii_case("null") {
                    cfg.in1 = None;
                } else {
                    cfg.in1 = Some(PathBuf::from(val));
                }
            }
            "in2" => {
                if val.is_empty() || val.eq_ignore_ascii_case("null") {
                    cfg.in2 = None;
                } else {
                    cfg.in2 = Some(PathBuf::from(val));
                }
            }
            "out" | "outm" | "outmerged" => {
                if val.is_empty() || val.eq_ignore_ascii_case("null") {
                    cfg.out = None;
                } else {
                    cfg.out = Some(PathBuf::from(val));
                }
            }
            "outu" | "outu1" => {
                if val.is_empty() || val.eq_ignore_ascii_case("null") {
                    cfg.outu1 = None;
                } else {
                    cfg.outu1 = Some(PathBuf::from(val));
                }
            }
            "outu2" => {
                if val.is_empty() || val.eq_ignore_ascii_case("null") {
                    cfg.outu2 = None;
                } else {
                    cfg.outu2 = Some(PathBuf::from(val));
                }
            }
            "outadapter" | "outa" => {
                if val.is_empty() || val.eq_ignore_ascii_case("null") {
                    cfg.outadapter = None;
                } else {
                    cfg.outadapter = Some(PathBuf::from(val));
                }
            }
            "ihist" | "hist" => {
                if val.is_empty() || val.eq_ignore_ascii_case("null") {
                    cfg.ihist = None;
                } else {
                    cfg.ihist = Some(PathBuf::from(val));
                }
            }
            "showhiststats" => cfg.showhiststats = parse_bool(val, &key)?,
            "t" | "threads" => {
                let t: usize = val
                    .parse()
                    .map_err(|_| format!("invalid thread count: {val}"))?;
                if t == 0 {
                    return Err("threads must be >= 1".to_string());
                }
                cfg.threads = t;
            }
            "ordered" => cfg.ordered = parse_bool(val, &key)?,
            "ow" | "overwrite" => cfg.overwrite = parse_bool(val, &key)?,
            "ziplevel" | "zl" => {
                let zl: u32 = val
                    .parse()
                    .map_err(|_| format!("invalid ziplevel: {val}"))?;
                cfg.ziplevel = zl.clamp(1, 9);
            }
            "pigz" | "unpigz" => {
                let _ = parse_bool(val, &key)?;
            }
            "reads" => {
                let r: i64 = val
                    .parse()
                    .map_err(|_| format!("invalid reads limit: {val}"))?;
                cfg.reads_limit = if r < 0 { None } else { Some(r as u64) };
            }

            // Presets
            "strict" => {
                if parse_bool(val, &key)? {
                    preset = Some("strict");
                }
            }
            "verystrict" | "vstrict" => {
                if parse_bool(val, &key)? {
                    preset = Some("verystrict");
                }
            }
            "ultrastrict" | "ustrict" => {
                if parse_bool(val, &key)? {
                    preset = Some("ultrastrict");
                }
            }
            "maxstrict" | "xstrict" => {
                if parse_bool(val, &key)? {
                    preset = Some("maxstrict");
                }
            }
            "loose" => {
                if parse_bool(val, &key)? {
                    preset = Some("loose");
                }
            }
            "veryloose" | "vloose" => {
                if parse_bool(val, &key)? {
                    preset = Some("veryloose");
                }
            }
            "maxloose" | "xloose" => {
                if parse_bool(val, &key)? {
                    preset = Some("maxloose");
                }
            }
            "fast" => {
                if parse_bool(val, &key)? {
                    cfg.fast_mode = true;
                    preset = Some("fast");
                }
            }

            // Mode switches
            "ratiomode" => ov.ratio_mode = Some(parse_bool(val, &key)?),
            "flatmode" => ov.flat_mode = Some(parse_bool(val, &key)?),

            // Thresholds
            "minoverlap" => {
                ov.min_overlap = Some(
                    val.parse()
                        .map_err(|_| format!("invalid minoverlap: {val}"))?,
                );
            }
            "minoverlap0" => {
                ov.min_overlap0 = Some(
                    val.parse()
                        .map_err(|_| format!("invalid minoverlap0: {val}"))?,
                );
            }
            "mininsert" => {
                ov.min_insert = Some(
                    val.parse()
                        .map_err(|_| format!("invalid mininsert: {val}"))?,
                );
            }
            "mininsert0" => {
                ov.min_insert0 = Some(
                    val.parse()
                        .map_err(|_| format!("invalid mininsert0: {val}"))?,
                );
            }
            "mismatches" | "maxmismatches" | "maxbad" => {
                ov.max_mismatches = Some(
                    val.parse()
                        .map_err(|_| format!("invalid mismatches: {val}"))?,
                );
            }
            "margin" => {
                ov.margin = Some(val.parse().map_err(|_| format!("invalid margin: {val}"))?);
            }
            "maxratio" => {
                ov.max_ratio = Some(
                    val.parse()
                        .map_err(|_| format!("invalid maxratio: {val}"))?,
                );
            }
            "ratiomargin" => {
                ov.ratio_margin = Some(
                    val.parse()
                        .map_err(|_| format!("invalid ratiomargin: {val}"))?,
                );
            }
            "ratiooffset" => {
                ov.ratio_offset = Some(
                    val.parse()
                        .map_err(|_| format!("invalid ratiooffset: {val}"))?,
                );
            }
            "efilter" => {
                ov.efilter = Some(
                    val.parse()
                        .map_err(|_| format!("invalid efilter: {val}"))?,
                );
            }
            "pfilter" => {
                ov.pfilter = Some(
                    val.parse()
                        .map_err(|_| format!("invalid pfilter: {val}"))?,
                );
            }

            // Quality & entropy
            "minq" => {
                let q: i32 = val.parse().map_err(|_| format!("invalid minq: {val}"))?;
                cfg.min_q = q.clamp(0, 41) as u8;
            }
            "maxq" => {
                let q: i32 = val.parse().map_err(|_| format!("invalid maxq: {val}"))?;
                cfg.max_q = q.clamp(2, 60) as u8;
            }
            "entropy" => {
                if let Ok(b) = parse_bool(val, &key) {
                    cfg.entropy_enabled = b;
                } else if let Ok(v) = val.parse::<f32>() {
                    cfg.entropy_enabled = v > 0.0;
                    ov.min_entropy = Some(if v <= 1.0 {
                        (v * 100.0).round() as i32
                    } else {
                        v.round() as i32
                    });
                } else {
                    return Err(format!("invalid entropy: {val}"));
                }
            }
            "minentropy" => {
                let v: f32 = val
                    .parse()
                    .map_err(|_| format!("invalid minentropy: {val}"))?;
                cfg.entropy_enabled = v > 0.0;
                ov.min_entropy = Some(if v <= 1.0 && v > 0.0 {
                    (v * 100.0).round() as i32
                } else {
                    v.round() as i32
                });
            }
            "qtrim" => ov.qtrim = Some(parse_qtrim(val)?),
            "trimq" => {
                ov.trimq = Some(
                    val.parse()
                        .map_err(|_| format!("invalid trimq: {val}"))?,
                );
            }
            "maq" | "minavgquality" => {
                cfg.maq = val.parse().map_err(|_| format!("invalid maq: {val}"))?;
            }
            "adapter1" => {
                if !val.is_empty() && !val.eq_ignore_ascii_case("null") {
                    cfg.adapter1 = Some(val.to_ascii_uppercase().into_bytes());
                }
            }
            "adapter2" => {
                if !val.is_empty() && !val.eq_ignore_ascii_case("null") {
                    cfg.adapter2 = Some(val.to_ascii_uppercase().into_bytes());
                }
            }
            _ => {
                return Err(format!("unknown parameter: {arg}"));
            }
        }
    }

    // Apply preset parameters (calibrated via black-box probing of stock BBMerge 38.94)
    if let Some(p) = preset {
        match p {
            "strict" => {
                cfg.max_ratio = 0.08;
                cfg.ratio_margin = 6.5;
                cfg.efilter = 4.0;
                cfg.pfilter = 0.0002;
                cfg.min_overlap = 12;
                cfg.min_overlap0 = 10;
                cfg.max_mismatches = 2;
                cfg.margin = 3;
            }
            "verystrict" => {
                cfg.max_ratio = 0.05;
                cfg.ratio_margin = 10.0;
                cfg.efilter = 2.0;
                cfg.pfilter = 0.0008;
                cfg.min_overlap = 14;
                cfg.min_overlap0 = 13;
                cfg.max_mismatches = 1;
                cfg.margin = 3;
            }
            "ultrastrict" => {
                cfg.max_ratio = 0.045;
                cfg.ratio_margin = 14.0;
                cfg.efilter = 2.0;
                cfg.pfilter = 0.002;
                cfg.min_overlap = 16;
                cfg.min_overlap0 = 16;
                cfg.max_mismatches = 2;
                cfg.margin = 2;
                cfg.flat_mode = true;
                cfg.require_both = true;
            }
            "maxstrict" => {
                cfg.max_ratio = 0.035;
                cfg.ratio_margin = 20.0;
                cfg.efilter = 2.0;
                cfg.pfilter = 0.005;
                cfg.min_overlap = 18;
                cfg.min_overlap0 = 16;
                cfg.max_mismatches = 2;
                cfg.margin = 2;
                cfg.flat_mode = true;
                cfg.require_both = true;
            }
            "loose" => {
                cfg.max_ratio = 0.12;
                cfg.ratio_margin = 4.0;
                cfg.efilter = 8.0;
                cfg.pfilter = 0.00001;
                cfg.min_overlap = 8;
                cfg.min_overlap0 = 8;
                cfg.max_mismatches = 5;
                cfg.margin = 2;
            }
            "veryloose" => {
                cfg.max_ratio = 0.13;
                cfg.ratio_margin = 3.0;
                cfg.efilter = 8.0;
                cfg.pfilter = 0.000004;
                cfg.min_overlap = 6;
                cfg.min_overlap0 = 6;
                cfg.max_mismatches = 6;
                cfg.margin = 2;
            }
            "maxloose" => {
                cfg.max_ratio = 0.21;
                cfg.ratio_margin = 2.5;
                cfg.efilter = 8.0;
                cfg.pfilter = 0.000001;
                cfg.min_overlap = 6;
                cfg.min_overlap0 = 6;
                cfg.max_mismatches = 8;
                cfg.margin = 1;
            }
            "fast" => {
                cfg.max_ratio = 0.08;
                cfg.ratio_margin = 2.5;
                cfg.min_second_ratio = 0.08;
                cfg.efilter = 8.0;
                cfg.pfilter = 0.0002;
                cfg.min_entropy = 39;
                cfg.min_insert0 = 50;
                cfg.min_overlap = 9;
                cfg.min_overlap0 = 8;
            }
            _ => {}
        }
    }

    // Apply explicit CLI overrides on top of presets
    if let Some(v) = ov.ratio_mode {
        cfg.ratio_mode = v;
    }
    if let Some(v) = ov.flat_mode {
        cfg.flat_mode = v;
        // If flatmode=t was explicitly requested without ratiomode=t, enable flat mode
        if v && ov.ratio_mode.is_none() {
            // Keep ratio_mode true unless user passed ratiomode=f (matches stock bbmerge!)
        }
    }
    if !cfg.ratio_mode && !cfg.flat_mode {
        cfg.ratio_mode = true;
    }
    if let Some(v) = ov.min_overlap {
        cfg.min_overlap = v;
        if ov.min_overlap0.is_none() && cfg.min_overlap0 > v {
            cfg.min_overlap0 = v;
        }
    }
    if let Some(v) = ov.min_overlap0 {
        cfg.min_overlap0 = v;
    }
    if let Some(v) = ov.min_insert {
        cfg.min_insert = v;
        if ov.min_insert0.is_none() && cfg.min_insert0 > v {
            cfg.min_insert0 = v;
        }
    }
    if let Some(v) = ov.min_insert0 {
        cfg.min_insert0 = v;
    }
    if let Some(v) = ov.max_mismatches {
        cfg.max_mismatches = v;
    }
    if let Some(v) = ov.margin {
        cfg.margin = v;
    }
    if let Some(v) = ov.max_ratio {
        cfg.max_ratio = v;
    }
    if let Some(v) = ov.ratio_margin {
        cfg.ratio_margin = v;
    }
    if let Some(v) = ov.ratio_offset {
        cfg.ratio_offset = v;
    }
    if let Some(v) = ov.efilter {
        cfg.efilter = v;
    }
    if let Some(v) = ov.pfilter {
        cfg.pfilter = v;
    }
    if let Some(v) = ov.min_entropy {
        cfg.min_entropy = v;
    }
    if let Some(v) = ov.qtrim {
        cfg.qtrim = v;
    }
    if let Some(v) = ov.trimq {
        cfg.trimq = v;
    }

    if cfg.in1.is_none() {
        return Err("missing required input file (in= or in1=)".to_string());
    }
    cfg.interleaved_in = cfg.in2.is_none();
    cfg.interleaved_outu = cfg.outu1.is_some() && cfg.outu2.is_none();

    if !cfg.overwrite {
        for p in [
            cfg.out.as_ref(),
            cfg.outu1.as_ref(),
            cfg.outu2.as_ref(),
            cfg.outadapter.as_ref(),
            cfg.ihist.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            if p.exists() {
                return Err(format!(
                    "output file exists and overwrite=f: {}",
                    p.display()
                ));
            }
        }
    }

    Ok(CliAction::Run(Box::new(cfg)))
}
