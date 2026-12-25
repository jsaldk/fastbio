use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuncKind {
    Const,
    Linear,
    Sqrt,
    Log,
}

#[derive(Debug, Clone, Copy)]
pub struct ScoreFunc {
    pub kind: FuncKind,
    pub c: f64,
    pub m: f64,
}

impl ScoreFunc {
    pub fn parse(s: &str) -> Result<Self, String> {
        let parts: Vec<&str> = s.split(',').collect();
        if parts.len() != 3 {
            return Err(format!("invalid function specification: '{s}'"));
        }
        let kind = match parts[0] {
            "C" | "c" => FuncKind::Const,
            "L" | "l" => FuncKind::Linear,
            "S" | "s" => FuncKind::Sqrt,
            "G" | "g" => FuncKind::Log,
            other => return Err(format!("unknown function type '{other}' in '{s}'")),
        };
        let c: f64 = parts[1]
            .parse()
            .map_err(|_| format!("invalid constant '{}' in '{s}'", parts[1]))?;
        let m: f64 = parts[2]
            .parse()
            .map_err(|_| format!("invalid multiplier '{}' in '{s}'", parts[2]))?;
        Ok(Self { kind, c, m })
    }

    #[inline]
    pub fn eval_f64(&self, x: usize) -> f64 {
        let xf = x as f64;
        match self.kind {
            FuncKind::Const => self.c,
            FuncKind::Linear => self.c + self.m * xf,
            FuncKind::Sqrt => self.c + self.m * xf.sqrt(),
            FuncKind::Log => self.c + self.m * xf.max(1.0).ln(),
        }
    }

    #[inline]
    pub fn eval_i32_trunc(&self, x: usize) -> i32 {
        self.eval_f64(x).trunc() as i32
    }

    #[inline]
    pub fn eval_usize_floor(&self, x: usize, min_val: usize) -> usize {
        let v = self.eval_f64(x).floor();
        if v < min_val as f64 {
            min_val
        } else {
            v as usize
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFormat {
    Fastq,
    Fasta,
    Raw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MateOrient {
    Fr,
    Rf,
    Ff,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportMode {
    Default,
    K(usize),
    All,
}

#[derive(Debug, Clone)]
pub struct AlignConfig {
    pub index_prefix: String,
    pub unpaired: Vec<PathBuf>,
    pub mates1: Vec<PathBuf>,
    pub mates2: Vec<PathBuf>,
    pub interleaved: Vec<PathBuf>,
    pub output_sam: Option<PathBuf>,
    pub input_format: InputFormat,
    pub phred_offset: u8,
    pub trim5: usize,
    pub trim3: usize,
    pub skip: usize,
    pub upto: Option<usize>,

    // Alignment mode & seed parameters
    pub local: bool,
    pub seed_mm: u8,      // -N 0|1
    pub seed_len: usize,  // -L
    pub seed_ival: ScoreFunc, // -i
    pub n_ceil: ScoreFunc,
    pub dpad: usize,      // --dpad
    pub gbar: usize,      // --gbar
    pub ignore_quals: bool,
    pub nofw: bool,
    pub norc: bool,
    pub no_1mm_upfront: bool,

    // Scoring
    pub ma: i32,
    pub ma_explicit: bool,
    pub mp_max: i32,
    pub mp_min: i32,
    pub np: i32,
    pub rdg_open: i32,
    pub rdg_ext: i32,
    pub rfg_open: i32,
    pub rfg_ext: i32,
    pub score_min: ScoreFunc,
    pub score_min_explicit: bool,

    // Effort
    pub max_fails: usize, // -D
    pub max_reseeds: usize, // -R

    // Reporting
    pub report_mode: ReportMode,

    // Paired-end
    pub minins: i32,
    pub maxins: i32,
    pub orient: MateOrient,
    pub no_mixed: bool,
    pub no_discordant: bool,
    pub dovetail: bool,
    pub no_contain: bool,
    pub no_overlap: bool,

    // Output formatting
    pub no_unal: bool,
    pub no_head: bool,
    pub no_sq: bool,
    pub rg_id: Option<String>,
    pub rg_tags: Vec<String>,
    pub omit_sec_seq: bool,
    pub xeq: bool,
    pub quiet: bool,

    // Performance & determinism
    pub threads: usize,
    pub reorder: bool,
    pub rng_seed: u64,
    pub cmdline: String,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            index_prefix: String::new(),
            unpaired: Vec::new(),
            mates1: Vec::new(),
            mates2: Vec::new(),
            interleaved: Vec::new(),
            output_sam: None,
            input_format: InputFormat::Fastq,
            phred_offset: 33,
            trim5: 0,
            trim3: 0,
            skip: 0,
            upto: None,
            local: false,
            seed_mm: 0,
            seed_len: 22,
            seed_ival: ScoreFunc {
                kind: FuncKind::Sqrt,
                c: 1.0,
                m: 1.15,
            },
            n_ceil: ScoreFunc {
                kind: FuncKind::Linear,
                c: 0.0,
                m: 0.15,
            },
            dpad: 15,
            gbar: 4,
            ignore_quals: false,
            nofw: false,
            norc: false,
            no_1mm_upfront: false,
            ma: 0,
            ma_explicit: false,
            mp_max: 6,
            mp_min: 2,
            np: 1,
            rdg_open: 5,
            rdg_ext: 3,
            rfg_open: 5,
            rfg_ext: 3,
            score_min: ScoreFunc {
                kind: FuncKind::Linear,
                c: -0.6,
                m: -0.6,
            },
            score_min_explicit: false,
            max_fails: 15,
            max_reseeds: 2,
            report_mode: ReportMode::Default,
            minins: 0,
            maxins: 500,
            orient: MateOrient::Fr,
            no_mixed: false,
            no_discordant: false,
            dovetail: false,
            no_contain: false,
            no_overlap: false,
            no_unal: false,
            no_head: false,
            no_sq: false,
            rg_id: None,
            rg_tags: Vec::new(),
            omit_sec_seq: false,
            xeq: false,
            quiet: false,
            threads: 1,
            reorder: false,
            rng_seed: 0,
            cmdline: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BuildConfig {
    pub inputs: Vec<PathBuf>,
    pub output_prefix: String,
    pub threads: usize,
    pub off_rate: u32,
    pub ftab_chars: u32,
    pub quiet: bool,
    pub verbose: bool,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            inputs: Vec::new(),
            output_prefix: String::new(),
            threads: 1,
            off_rate: 4,
            ftab_chars: 10,
            quiet: false,
            verbose: false,
        }
    }
}

pub enum Command {
    Align(Box<AlignConfig>),
    Build(BuildConfig),
    Version,
    Info,
    Help,
}

fn push_csv_paths(dst: &mut Vec<PathBuf>, arg: &str) {
    for part in arg.split(',') {
        if !part.is_empty() {
            dst.push(PathBuf::from(part));
        }
    }
}

fn parse_pair_i32(s: &str, name: &str) -> Result<(i32, i32), String> {
    let mut it = s.split(',');
    let a = it
        .next()
        .ok_or_else(|| format!("missing first value for {name}"))?
        .parse::<i32>()
        .map_err(|_| format!("invalid integer in {name}: '{s}'"))?;
    let b = match it.next() {
        Some(v) => v
            .parse::<i32>()
            .map_err(|_| format!("invalid second integer in {name}: '{s}'"))?,
        None => a,
    };
    Ok((a, b))
}

pub fn parse_align_args(args: &[String], full_cmdline: String) -> Result<Command, String> {
    let mut cfg = AlignConfig {
        cmdline: full_cmdline,
        ..Default::default()
    };
    let mut i = 0;

    let apply_preset = |cfg: &mut AlignConfig, name: &str| {
        match name {
            "--very-fast" => {
                cfg.local = false;
                cfg.max_fails = 5;
                cfg.max_reseeds = 1;
                cfg.seed_mm = 0;
                cfg.seed_len = 22;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 0.0, m: 2.50 };
            }
            "--fast" => {
                cfg.local = false;
                cfg.max_fails = 10;
                cfg.max_reseeds = 2;
                cfg.seed_mm = 0;
                cfg.seed_len = 22;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 0.0, m: 2.50 };
            }
            "--sensitive" => {
                cfg.local = false;
                cfg.max_fails = 15;
                cfg.max_reseeds = 2;
                cfg.seed_mm = 0;
                cfg.seed_len = 22;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 1.0, m: 1.15 };
            }
            "--very-sensitive" => {
                cfg.local = false;
                cfg.max_fails = 20;
                cfg.max_reseeds = 3;
                cfg.seed_mm = 0;
                cfg.seed_len = 20;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 1.0, m: 0.50 };
            }
            "--very-fast-local" => {
                cfg.local = true;
                cfg.max_fails = 5;
                cfg.max_reseeds = 1;
                cfg.seed_mm = 0;
                cfg.seed_len = 25;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 1.0, m: 2.00 };
            }
            "--fast-local" => {
                cfg.local = true;
                cfg.max_fails = 10;
                cfg.max_reseeds = 2;
                cfg.seed_mm = 0;
                cfg.seed_len = 22;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 1.0, m: 1.75 };
            }
            "--sensitive-local" => {
                cfg.local = true;
                cfg.max_fails = 15;
                cfg.max_reseeds = 2;
                cfg.seed_mm = 0;
                cfg.seed_len = 20;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 1.0, m: 0.75 };
            }
            "--very-sensitive-local" => {
                cfg.local = true;
                cfg.max_fails = 20;
                cfg.max_reseeds = 3;
                cfg.seed_mm = 0;
                cfg.seed_len = 20;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 1.0, m: 0.50 };
            }
            _ => {}
        }
    };

    let mut positional: Vec<String> = Vec::new();
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<&str, String> {
            *idx += 1;
            if *idx >= args.len() {
                return Err(format!("option {flag} requires an argument"));
            }
            Ok(args[*idx].as_str())
        };
        match a {
            "-h" | "--help" => return Ok(Command::Help),
            "--version" => return Ok(Command::Version),
            "--info" => return Ok(Command::Info),
            "-x" => cfg.index_prefix = next(&mut i, a)?.to_string(),
            "-U" => push_csv_paths(&mut cfg.unpaired, next(&mut i, a)?),
            "-1" => push_csv_paths(&mut cfg.mates1, next(&mut i, a)?),
            "-2" => push_csv_paths(&mut cfg.mates2, next(&mut i, a)?),
            "--interleaved" => push_csv_paths(&mut cfg.interleaved, next(&mut i, a)?),
            "-S" => {
                let p = next(&mut i, a)?;
                cfg.output_sam = if p == "-" { None } else { Some(PathBuf::from(p)) };
            }
            "-q" => cfg.input_format = InputFormat::Fastq,
            "-f" => cfg.input_format = InputFormat::Fasta,
            "-r" => cfg.input_format = InputFormat::Raw,
            "--phred33" => cfg.phred_offset = 33,
            "--phred64" => cfg.phred_offset = 64,
            "-5" | "--trim5" => cfg.trim5 = next(&mut i, a)?.parse().map_err(|_| "invalid -5")?,
            "-3" | "--trim3" => cfg.trim3 = next(&mut i, a)?.parse().map_err(|_| "invalid -3")?,
            "-s" | "--skip" => cfg.skip = next(&mut i, a)?.parse().map_err(|_| "invalid -s")?,
            "-u" | "--upto" => {
                cfg.upto = Some(next(&mut i, a)?.parse().map_err(|_| "invalid -u")?)
            }
            "--end-to-end" => cfg.local = false,
            "--local" => {
                cfg.local = true;
                // Update default seed_len & interval if still at E2E default
                cfg.seed_len = 20;
                cfg.seed_ival = ScoreFunc { kind: FuncKind::Sqrt, c: 1.0, m: 0.75 };
            }
            "--very-fast"
            | "--fast"
            | "--sensitive"
            | "--very-sensitive"
            | "--very-fast-local"
            | "--fast-local"
            | "--sensitive-local"
            | "--very-sensitive-local" => apply_preset(&mut cfg, a),
            "-N" => {
                let v: u8 = next(&mut i, a)?.parse().map_err(|_| "invalid -N")?;
                if v > 1 {
                    return Err("-N must be 0 or 1".to_string());
                }
                cfg.seed_mm = v;
            }
            "-L" => {
                cfg.seed_len = next(&mut i, a)?.parse().map_err(|_| "invalid -L")?;
            }
            "-i" => cfg.seed_ival = ScoreFunc::parse(next(&mut i, a)?)?,
            "--n-ceil" => cfg.n_ceil = ScoreFunc::parse(next(&mut i, a)?)?,
            "--dpad" => cfg.dpad = next(&mut i, a)?.parse().map_err(|_| "invalid --dpad")?,
            "--gbar" => cfg.gbar = next(&mut i, a)?.parse().map_err(|_| "invalid --gbar")?,
            "--ignore-quals" => cfg.ignore_quals = true,
            "--nofw" => cfg.nofw = true,
            "--norc" => cfg.norc = true,
            "--no-1mm-upfront" => cfg.no_1mm_upfront = true,
            "--ma" => {
                cfg.ma = next(&mut i, a)?.parse().map_err(|_| "invalid --ma")?;
                cfg.ma_explicit = true;
            }
            "--mp" => {
                let s = next(&mut i, a)?;
                if s.contains(',') {
                    let (mx, mn) = parse_pair_i32(s, "--mp")?;
                    cfg.mp_max = mx;
                    cfg.mp_min = mn;
                } else {
                    cfg.mp_max = s.parse().map_err(|_| "invalid --mp")?;
                    cfg.mp_min = (cfg.mp_max / 3).max(1);
                }
            }
            "--np" => cfg.np = next(&mut i, a)?.parse().map_err(|_| "invalid --np")?,
            "--rdg" => {
                let (o, e) = parse_pair_i32(next(&mut i, a)?, "--rdg")?;
                cfg.rdg_open = o;
                cfg.rdg_ext = e;
            }
            "--rfg" => {
                let (o, e) = parse_pair_i32(next(&mut i, a)?, "--rfg")?;
                cfg.rfg_open = o;
                cfg.rfg_ext = e;
            }
            "--score-min" => {
                cfg.score_min = ScoreFunc::parse(next(&mut i, a)?)?;
                cfg.score_min_explicit = true;
            }
            "-D" => cfg.max_fails = next(&mut i, a)?.parse().map_err(|_| "invalid -D")?,
            "-R" => cfg.max_reseeds = next(&mut i, a)?.parse().map_err(|_| "invalid -R")?,
            "-k" => {
                let k: usize = next(&mut i, a)?.parse().map_err(|_| "invalid -k")?;
                cfg.report_mode = ReportMode::K(k);
            }
            "-a" | "--all" => cfg.report_mode = ReportMode::All,
            "-I" | "--minins" => cfg.minins = next(&mut i, a)?.parse().map_err(|_| "invalid -I")?,
            "-X" | "--maxins" => cfg.maxins = next(&mut i, a)?.parse().map_err(|_| "invalid -X")?,
            "--fr" => cfg.orient = MateOrient::Fr,
            "--rf" => cfg.orient = MateOrient::Rf,
            "--ff" => cfg.orient = MateOrient::Ff,
            "--no-mixed" => cfg.no_mixed = true,
            "--no-discordant" => cfg.no_discordant = true,
            "--dovetail" => cfg.dovetail = true,
            "--no-contain" => cfg.no_contain = true,
            "--no-overlap" => cfg.no_overlap = true,
            "--no-unal" => cfg.no_unal = true,
            "--no-head" | "--no-hd" => cfg.no_head = true,
            "--no-sq" => cfg.no_sq = true,
            "--rg-id" => cfg.rg_id = Some(next(&mut i, a)?.to_string()),
            "--rg" => cfg.rg_tags.push(next(&mut i, a)?.to_string()),
            "--omit-sec-seq" => cfg.omit_sec_seq = true,
            "--xeq" => cfg.xeq = true,
            "--quiet" => cfg.quiet = true,
            "-p" | "--threads" => {
                cfg.threads = next(&mut i, a)?.parse().map_err(|_| "invalid -p")?;
                if cfg.threads == 0 {
                    cfg.threads = 1;
                }
            }
            "--reorder" => cfg.reorder = true,
            "--mm" | "-t" | "--time" | "--non-deterministic" => {}
            "--seed" => cfg.rng_seed = next(&mut i, a)?.parse().map_err(|_| "invalid --seed")?,
            "--wrapper" => {
                let _ = next(&mut i, a)?;
            }
            other if other.starts_with("--") => {
                return Err(format!("unrecognized option: {other}"));
            }
            other if other.starts_with('-') && other.len() > 2 => {
                // Handle glued short options like -p16, -L20, -N1, -k5, -xidx
                let flag = &other[..2];
                let val = &other[2..];
                match flag {
                    "-x" => cfg.index_prefix = val.to_string(),
                    "-U" => push_csv_paths(&mut cfg.unpaired, val),
                    "-1" => push_csv_paths(&mut cfg.mates1, val),
                    "-2" => push_csv_paths(&mut cfg.mates2, val),
                    "-S" => cfg.output_sam = Some(PathBuf::from(val)),
                    "-p" => cfg.threads = val.parse().map_err(|_| "invalid -p")?,
                    "-L" => cfg.seed_len = val.parse().map_err(|_| "invalid -L")?,
                    "-N" => cfg.seed_mm = val.parse().map_err(|_| "invalid -N")?,
                    "-D" => cfg.max_fails = val.parse().map_err(|_| "invalid -D")?,
                    "-R" => cfg.max_reseeds = val.parse().map_err(|_| "invalid -R")?,
                    "-I" => cfg.minins = val.parse().map_err(|_| "invalid -I")?,
                    "-X" => cfg.maxins = val.parse().map_err(|_| "invalid -X")?,
                    "-k" => cfg.report_mode = ReportMode::K(val.parse().map_err(|_| "invalid -k")?),
                    "-i" => cfg.seed_ival = ScoreFunc::parse(val)?,
                    _ => return Err(format!("unrecognized option: {other}")),
                }
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    if cfg.index_prefix.is_empty() && !positional.is_empty() {
        cfg.index_prefix = positional.remove(0);
    }
    if cfg.unpaired.is_empty()
        && cfg.mates1.is_empty()
        && cfg.interleaved.is_empty()
        && !positional.is_empty()
    {
        for p in positional {
            push_csv_paths(&mut cfg.unpaired, &p);
        }
    }

    if cfg.local {
        if !cfg.ma_explicit {
            cfg.ma = 2;
        }
        if !cfg.score_min_explicit {
            cfg.score_min = ScoreFunc {
                kind: FuncKind::Log,
                c: 20.0,
                m: 8.0,
            };
        }
    } else {
        if !cfg.ma_explicit {
            cfg.ma = 0;
        }
        if !cfg.score_min_explicit {
            cfg.score_min = ScoreFunc {
                kind: FuncKind::Linear,
                c: -0.6,
                m: -0.6,
            };
        }
    }

    if cfg.index_prefix.is_empty() {
        return Err("missing index prefix (-x <bt2-idx>)".to_string());
    }
    if cfg.unpaired.is_empty() && cfg.mates1.is_empty() && cfg.interleaved.is_empty() {
        return Err("missing read input (-U, -1/-2, or --interleaved)".to_string());
    }
    if !cfg.mates1.is_empty() && cfg.mates1.len() != cfg.mates2.len() {
        return Err("number of -1 and -2 mate files must match".to_string());
    }
    Ok(Command::Align(Box::new(cfg)))
}

pub fn parse_build_args(args: &[String]) -> Result<Command, String> {
    let mut cfg = BuildConfig::default();
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<&str, String> {
            *idx += 1;
            if *idx >= args.len() {
                return Err(format!("option {flag} requires an argument"));
            }
            Ok(args[*idx].as_str())
        };
        match a {
            "-h" | "--help" => return Ok(Command::Help),
            "--version" => return Ok(Command::Version),
            "--info" => return Ok(Command::Info),
            "-q" | "--quiet" => cfg.quiet = true,
            "--verbose" => cfg.verbose = true,
            "--threads" | "-p" => {
                cfg.threads = next(&mut i, a)?.parse().map_err(|_| "invalid --threads")?;
                if cfg.threads == 0 {
                    cfg.threads = 1;
                }
            }
            "-o" | "--offrate" => {
                cfg.off_rate = next(&mut i, a)?.parse().map_err(|_| "invalid --offrate")?;
            }
            "-t" | "--ftabchars" => {
                cfg.ftab_chars = next(&mut i, a)?.parse().map_err(|_| "invalid --ftabchars")?;
            }
            "-f" | "--noauto" | "--packed" | "--large-index" | "--noref" | "--justref" => {}
            "--bmax" | "--bmaxdivn" | "--dcv" | "--seed" | "--wrapper" => {
                let _ = next(&mut i, a)?;
            }
            other if other.starts_with('-') => {
                return Err(format!("unrecognized bowtie2-build option: {other}"));
            }
            other => pos.push(other.to_string()),
        }
        i += 1;
    }

    if pos.len() < 2 {
        return Err("usage: bowtie2-build [options] <reference_in> <bt2_base>".to_string());
    }
    cfg.output_prefix = pos.pop().unwrap();
    for p in pos {
        push_csv_paths(&mut cfg.inputs, &p);
    }
    Ok(Command::Build(cfg))
}

pub fn print_align_help() {
    eprintln!(
        "bowtie2-fast 0.2.0 (Bowtie 2 v2.4.2 compatible clean-room Rust + C SIMD)\n\
Usage:\n\
  bowtie2 [options]* -x <bt2-idx> {{-1 <m1> -2 <m2> | -U <r> | --interleaved <i>}} [-S <sam>]\n\
  bowtie2-build [options]* <reference_in> <bt2_base>\n\
\n\
Presets:\n\
  --very-fast, --fast, --sensitive (default), --very-sensitive\n\
  --very-fast-local, --fast-local, --sensitive-local, --very-sensitive-local\n\
\n\
Extra options:\n\
  --info      Show detected CPU SIMD dispatch level\n\
  --version   Print version information"
    );
}
