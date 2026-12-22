use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapMode {
    Cut,
    Split,
    Keep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortMode {
    Size,
    RevSize,
    Lex,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InfoAction {
    None,
    HelpShort,
    HelpLong,
    Version,
    Info,
    ShowSchemes,
    ShowSettings,
    ShowOutputName,
    ShowOutputSuffix,
}

#[derive(Debug, Clone)]
pub struct MclConfig {
    pub input: String,
    pub output: Option<String>,
    pub odir: Option<String>,
    pub prefix: String,
    pub suffix: String,
    pub use_input_dir: bool,

    pub abc_mode: bool,
    pub use_tab: Option<String>,
    pub abc_neg_log: bool,
    pub abc_neg_log10: bool,
    pub abc_tf: Option<String>,
    pub tf: Option<String>,

    pub inflation: f32,
    pub pre_inflation: Option<f32>,
    pub init_inflation: f32,
    pub init_loop_len: usize,
    pub max_iters: usize,

    pub center: f32,
    pub sum_loops: bool,
    pub discard_loops: bool,

    pub prune_num: usize,
    pub prune_thresh: Option<f32>,
    pub select_num: usize,
    pub recover_num: usize,
    pub recover_pct: f32,

    pub threads: usize,
    pub overlap: OverlapMode,
    pub sort_mode: SortMode,
    pub force_connected: bool,

    pub write_graph: Option<String>,
    pub write_graphx: Option<String>,
    pub write_limit: bool,
    pub show_iterands: bool,
    pub quiet: bool,

    pub info_action: InfoAction,
}

impl Default for MclConfig {
    fn default() -> Self {
        // Matches upstream MCL 14-137 `mcl -z` defaults (scheme 6).
        Self {
            input: String::new(),
            output: None,
            odir: None,
            prefix: String::new(),
            suffix: String::new(),
            use_input_dir: false,

            abc_mode: false,
            use_tab: None,
            abc_neg_log: false,
            abc_neg_log10: false,
            abc_tf: None,
            tf: None,

            inflation: 2.0,
            pre_inflation: None,
            init_inflation: 2.0,
            init_loop_len: 0,
            max_iters: 10_000,

            center: 1.0,
            sum_loops: false,
            discard_loops: true,

            prune_num: 10_000,
            prune_thresh: None,
            select_num: 1_100,
            recover_num: 1_400,
            recover_pct: 90.0,

            threads: 1,
            overlap: OverlapMode::Cut,
            sort_mode: SortMode::Size,
            force_connected: false,

            write_graph: None,
            write_graphx: None,
            write_limit: false,
            show_iterands: false,
            quiet: false,

            info_action: InfoAction::None,
        }
    }
}

impl MclConfig {
    pub fn apply_scheme(&mut self, scheme: usize) -> Result<(), String> {
        let (p, s, r, pct) = match scheme {
            1 => (3_000, 400, 500, 90.0),
            2 => (4_000, 500, 600, 90.0),
            3 => (5_000, 600, 700, 90.0),
            4 => (6_000, 700, 800, 90.0),
            5 => (7_000, 800, 900, 90.0),
            6 => (10_000, 1_100, 1_400, 90.0),
            7 => (10_000, 1_200, 1_600, 90.0),
            _ => return Err(format!("invalid -scheme {}: expected integer in 1..=7", scheme)),
        };
        self.prune_num = p;
        self.prune_thresh = None;
        self.select_num = s;
        self.recover_num = r;
        self.recover_pct = pct;
        Ok(())
    }

    pub fn effective_prune_thresh(&self) -> f32 {
        if let Some(p) = self.prune_thresh {
            p.max(0.0)
        } else if self.prune_num == 0 {
            0.0
        } else {
            1.0 / (self.prune_num as f32)
        }
    }

    pub fn default_suffix(&self) -> String {
        let mut s = format!("I{}", (self.inflation * 10.0).round() as i64);
        if !self.suffix.is_empty() {
            s.push('.');
            s.push_str(&self.suffix);
        }
        s
    }

    pub fn resolved_output_path(&self) -> String {
        if let Some(ref o) = self.output {
            return o.clone();
        }
        let base = if self.input == "-" || self.input.is_empty() {
            "mcl".to_string()
        } else {
            Path::new(&self.input)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| self.input.clone())
        };
        let fname = format!("{}out.{}.{}", self.prefix, base, self.default_suffix());
        if let Some(ref dir) = self.odir {
            Path::new(dir).join(fname).to_string_lossy().into_owned()
        } else if self.use_input_dir && self.input != "-" {
            if let Some(parent) = Path::new(&self.input).parent() {
                if !parent.as_os_str().is_empty() {
                    return parent.join(fname).to_string_lossy().into_owned();
                }
            }
            fname
        } else {
            fname
        }
    }
}

fn parse_yn(val: &str, flag: &str) -> Result<bool, String> {
    match val {
        "y" | "Y" | "yes" | "1" | "true" => Ok(true),
        "n" | "N" | "no" | "0" | "false" => Ok(false),
        _ => Err(format!("invalid value '{}' for {} (expected y or n)", val, flag)),
    }
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<MclConfig, String> {
    let raw: Vec<String> = args.into_iter().collect();
    let mut cfg = MclConfig::default();
    let mut i = 1usize;

    if raw.len() <= 1 {
        cfg.info_action = InfoAction::HelpShort;
        return Ok(cfg);
    }

    while i < raw.len() {
        let tok = raw[i].as_str();
        // Support --opt=val and -opt=val forms as well as space-separated args.
        let (opt, inline_val) = if tok.starts_with('-') && tok.len() > 1 {
            if let Some(eq) = tok.find('=') {
                (&tok[..eq], Some(&tok[eq + 1..]))
            } else {
                (tok, None)
            }
        } else {
            (tok, None)
        };

        let mut next_val = |flag: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                Ok(v.to_string())
            } else {
                i += 1;
                if i >= raw.len() {
                    Err(format!("missing argument for {}", flag))
                } else {
                    Ok(raw[i].clone())
                }
            }
        };

        match opt {
            "-h" => {
                cfg.info_action = InfoAction::HelpShort;
                return Ok(cfg);
            }
            "--help" => {
                cfg.info_action = InfoAction::HelpLong;
                return Ok(cfg);
            }
            "--version" => {
                cfg.info_action = InfoAction::Version;
                return Ok(cfg);
            }
            "--info" => {
                cfg.info_action = InfoAction::Info;
                return Ok(cfg);
            }
            "--show-schemes" => {
                cfg.info_action = InfoAction::ShowSchemes;
                return Ok(cfg);
            }
            "-z" => {
                cfg.info_action = InfoAction::ShowSettings;
            }
            "-az" => {
                cfg.info_action = InfoAction::ShowOutputName;
            }
            "-ax" => {
                cfg.info_action = InfoAction::ShowOutputSuffix;
            }
            "--abc" => {
                cfg.abc_mode = true;
            }
            "--abc-neg-log" => {
                cfg.abc_neg_log = true;
            }
            "--abc-neg-log10" => {
                cfg.abc_neg_log10 = true;
            }
            "-abc-tf" | "--abc-tf" => {
                cfg.abc_tf = Some(next_val(opt)?);
            }
            "-tf" | "--tf" => {
                cfg.tf = Some(next_val(opt)?);
            }
            "-use-tab" | "--use-tab" => {
                cfg.use_tab = Some(next_val(opt)?);
            }
            "-I" => {
                let v = next_val(opt)?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid -I value '{}'", v))?;
                if !f.is_finite() || f < 1.0 {
                    return Err(format!("-I must be >= 1.0, got '{}'", v));
                }
                cfg.inflation = f;
            }
            "-i" => {
                let v = next_val(opt)?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid -i value '{}'", v))?;
                cfg.init_inflation = f;
            }
            "-l" => {
                let v = next_val(opt)?;
                cfg.init_loop_len = v
                    .parse()
                    .map_err(|_| format!("invalid -l value '{}'", v))?;
            }
            "-L" => {
                let v = next_val(opt)?;
                cfg.max_iters = v
                    .parse()
                    .map_err(|_| format!("invalid -L value '{}'", v))?;
            }
            "-pi" => {
                let v = next_val(opt)?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid -pi value '{}'", v))?;
                if !f.is_finite() || f <= 0.0 {
                    return Err(format!("-pi must be > 0, got '{}'", v));
                }
                cfg.pre_inflation = Some(f);
            }
            "-c" => {
                let v = next_val(opt)?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid -c value '{}'", v))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("-c must be >= 0, got '{}'", v));
                }
                cfg.center = f;
            }
            "--sum-loops" => {
                cfg.sum_loops = true;
            }
            "-discard-loops" | "--discard-loops" => {
                let v = next_val(opt)?;
                cfg.discard_loops = parse_yn(&v, opt)?;
            }
            "-o" => {
                cfg.output = Some(next_val(opt)?);
            }
            "-odir" => {
                cfg.odir = Some(next_val(opt)?);
            }
            "-ap" => {
                cfg.prefix = next_val(opt)?;
            }
            "-aa" => {
                cfg.suffix = next_val(opt)?;
            }
            "--d" => {
                cfg.use_input_dir = true;
            }
            "-te" | "-threads" | "--threads" => {
                let v = next_val(opt)?;
                let t: usize = v
                    .parse()
                    .map_err(|_| format!("invalid {} value '{}'", opt, v))?;
                cfg.threads = if t == 0 { 1 } else { t };
            }
            "-scheme" => {
                let v = next_val(opt)?;
                let s: usize = v
                    .parse()
                    .map_err(|_| format!("invalid -scheme value '{}'", v))?;
                cfg.apply_scheme(s)?;
            }
            "-resource" => {
                let v = next_val(opt)?;
                let r: usize = v
                    .parse()
                    .map_err(|_| format!("invalid -resource value '{}'", v))?;
                cfg.select_num = r;
                cfg.recover_num = r;
            }
            "-P" => {
                let v = next_val(opt)?;
                cfg.prune_num = v
                    .parse()
                    .map_err(|_| format!("invalid -P value '{}'", v))?;
                cfg.prune_thresh = None;
            }
            "-p" => {
                let v = next_val(opt)?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid -p value '{}'", v))?;
                cfg.prune_thresh = Some(f);
            }
            "-S" => {
                let v = next_val(opt)?;
                cfg.select_num = v
                    .parse()
                    .map_err(|_| format!("invalid -S value '{}'", v))?;
            }
            "-R" => {
                let v = next_val(opt)?;
                cfg.recover_num = v
                    .parse()
                    .map_err(|_| format!("invalid -R value '{}'", v))?;
            }
            "-pct" => {
                let v = next_val(opt)?;
                let f: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid -pct value '{}'", v))?;
                cfg.recover_pct = f.clamp(0.0, 100.0);
            }
            "-force-connected" | "--force-connected" => {
                let v = next_val(opt)?;
                cfg.force_connected = parse_yn(&v, opt)?;
            }
            "-check-connected" | "--check-connected" => {
                let _ = next_val(opt)?;
            }
            "-overlap" | "--overlap" => {
                let v = next_val(opt)?;
                cfg.overlap = match v.as_str() {
                    "cut" => OverlapMode::Cut,
                    "split" => OverlapMode::Split,
                    "keep" => OverlapMode::Keep,
                    _ => return Err(format!("invalid -overlap '{}': expected cut|split|keep", v)),
                };
            }
            "-sort" | "--sort" => {
                let v = next_val(opt)?;
                cfg.sort_mode = match v.as_str() {
                    "size" => SortMode::Size,
                    "revsize" => SortMode::RevSize,
                    "lex" => SortMode::Lex,
                    "none" => SortMode::None,
                    _ => {
                        return Err(format!(
                            "invalid -sort '{}': expected size|revsize|lex|none",
                            v
                        ))
                    }
                };
            }
            "-write-graph" | "--write-graph" => {
                cfg.write_graph = Some(next_val(opt)?);
            }
            "-write-graphx" | "--write-graphx" => {
                cfg.write_graphx = Some(next_val(opt)?);
            }
            "--write-limit" => {
                cfg.write_limit = true;
            }
            "--show" => {
                cfg.show_iterands = true;
            }
            "-q" => {
                let v = next_val(opt)?;
                if !v.is_empty() {
                    cfg.quiet = true;
                }
            }
            "-V" => {
                let v = next_val(opt)?;
                if v == "all" {
                    cfg.quiet = true;
                }
            }
            "-v" => {
                let _ = next_val(opt)?;
                cfg.quiet = false;
            }
            // Benign upstream logging / tuning options accepted for drop-in CLI parity
            "-warn-factor" | "-warn-pct" | "-digits" | "-annot" | "-sparse" | "-show-log"
            | "-analyze" => {
                let _ = next_val(opt)?;
            }
            "-" => {
                if cfg.input.is_empty() {
                    cfg.input = "-".to_string();
                } else {
                    return Err("unexpected extra positional argument '-'".to_string());
                }
            }
            other if other.starts_with('-') => {
                return Err(format!("unrecognized option '{}'", other));
            }
            pos => {
                if cfg.input.is_empty() {
                    cfg.input = pos.to_string();
                } else {
                    return Err(format!("unexpected extra positional argument '{}'", pos));
                }
            }
        }
        i += 1;
    }

    if cfg.info_action == InfoAction::None && cfg.input.is_empty() {
        return Err("missing input file (use -h for help)".to_string());
    }

    Ok(cfg)
}

pub fn print_schemes() {
    println!("             Pruning      Selection       Recovery  Recover percentage");
    println!("Scheme 1        3000            400            500             90");
    println!("Scheme 2        4000            500            600             90");
    println!("Scheme 3        5000            600            700             90");
    println!("Scheme 4        6000            700            800             90");
    println!("Scheme 5        7000            800            900             90");
    println!("Scheme 6       10000           1100           1400             90");
    println!("Scheme 7       10000           1200           1600             90");
}

pub fn print_settings(cfg: &MclConfig) {
    println!("[mcl] cell size: 8");
    println!("[mcl] cell contents: int and float");
    println!("Prune number                               {:<12} [-P n]", cfg.prune_num);
    println!("Selection number                           {:<12} [-S n]", cfg.select_num);
    println!("Recovery number                            {:<12} [-R n]", cfg.recover_num);
    println!("Recovery percentage                        {:<12} [-pct n]", cfg.recover_pct as i32);
    println!("Initial loop length                        {:<12} [-l n]", cfg.init_loop_len);
    println!("Main loop length                           {:<12} [-L n]", cfg.max_iters);
    println!("Initial inflation                          {:<12.1} [-i f]", cfg.init_inflation);
    println!("Main inflation                             {:<12.1} [-I f]", cfg.inflation);
}

pub fn print_help(long: bool) {
    println!("mcl-fast {} (drop-in replacement for MCL 14-137)", env!("CARGO_PKG_VERSION"));
    println!();
    println!("Usage:");
    println!("  mcl-fast <graph.mci> -I 2.0 [options]");
    println!("  mcl-fast <input.abc> --abc -I 2.0 [options]");
    println!();
    println!("Core options:");
    println!("  -I <f>                 main inflation parameter [2.0]");
    println!("  -o <fname>             output file (- for stdout) [out.<in>.I<10*I>]");
    println!("  -te <int>              number of worker threads [1]");
    println!("  -scheme <1..7>         pruning preset (default: P=10000 S=1100 R=1400 pct=90)");
    println!("  --abc                  read label edge list (LABEL1 TAB LABEL2 [TAB WEIGHT])");
    println!("  -use-tab <fname>       dictionary file for native .mci input -> label output");
    if long {
        println!();
        println!("Transform & preprocessing:");
        println!("  --abc-neg-log10        apply -log10(w) to --abc input weights");
        println!("  --abc-neg-log          apply -ln(w) to --abc input weights");
        println!("  -abc-tf <spec>         comma-separated value transforms on --abc weights");
        println!("  -tf <spec>             comma-separated value transforms on matrix weights");
        println!("  -pi <f>                pre-inflation power after loop addition");
        println!("  -c <f>                 multiply self-loop weights by <f> [1.0]");
        println!("  --sum-loops            set loop weight to sum of neighbor weights");
        println!("  -discard-loops <y|n>   discard existing input loops before loop addition [y]");
        println!();
        println!("Pruning & clustering:");
        println!("  -P <int>               inverted rigid pruning threshold (p = 1/P) [10000]");
        println!("  -p <f>                 explicit rigid pruning threshold");
        println!("  -S <int>               selection number [1100]");
        println!("  -R <int>               recovery number [1400]");
        println!("  -pct <f>               recovery mass percentage [90]");
        println!("  -overlap <cut|split|keep>  overlap handling [cut]");
        println!("  -force-connected <y|n> split clusters into connected components [n]");
        println!("  -sort <size|revsize|lex|none>  cluster ordering [size]");
        println!("  -q <spec>              quiet logging");
        println!("  --show-schemes         display preset pruning schemes");
        println!("  --version / --info     show version / detected SIMD backend");
    }
}
