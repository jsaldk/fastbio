use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

#[derive(Clone, Debug)]
pub struct GlobalOpts {
    pub threads: usize,
    pub out_file: String,
    pub line_width: usize,
    pub seq_type: String,
    pub id_regexp: String,
    pub id_ncbi: bool,
    pub quiet: bool,
    pub compress_level: i32,
    pub alphabet_guess_seq_length: usize,
    pub infile_list: Option<String>,
    pub seq_type_explicit: bool,
}

impl Default for GlobalOpts {
    fn default() -> Self {
        let threads = std::env::var("SEQKIT_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(4);
        Self {
            threads,
            out_file: "-".to_string(),
            line_width: 60,
            seq_type: "auto".to_string(),
            id_regexp: r"^(\S+)\s?".to_string(),
            id_ncbi: false,
            quiet: false,
            compress_level: -1,
            alphabet_guess_seq_length: 10000,
            infile_list: None,
            seq_type_explicit: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgKind {
    Bool,
    Value,
    MultiCsv,
}

#[derive(Clone, Debug)]
pub struct FlagSpec {
    pub short: Option<char>,
    pub long: &'static str,
    pub kind: ArgKind,
}

pub struct ParsedArgs {
    pub global: GlobalOpts,
    pub bools: HashMap<String, bool>,
    pub values: HashMap<String, String>,
    pub multis: HashMap<String, Vec<String>>,
    pub positionals: Vec<String>,
    pub help: bool,
}

impl ParsedArgs {
    pub fn flag(&self, long: &str) -> bool {
        self.bools.get(long).copied().unwrap_or(false)
    }

    pub fn val(&self, long: &str) -> Option<&str> {
        self.values.get(long).map(|s| s.as_str())
    }

    pub fn val_usize(&self, long: &str, default: usize) -> Result<usize, String> {
        match self.val(long) {
            Some(s) => s
                .parse::<usize>()
                .map_err(|_| format!("invalid integer for --{}: {}", long, s)),
            None => Ok(default),
        }
    }

    pub fn val_i64(&self, long: &str, default: i64) -> Result<i64, String> {
        match self.val(long) {
            Some(s) => s
                .parse::<i64>()
                .map_err(|_| format!("invalid integer for --{}: {}", long, s)),
            None => Ok(default),
        }
    }

    pub fn val_f64(&self, long: &str, default: f64) -> Result<f64, String> {
        match self.val(long) {
            Some(s) => s
                .parse::<f64>()
                .map_err(|_| format!("invalid float for --{}: {}", long, s)),
            None => Ok(default),
        }
    }

    pub fn multi(&self, long: &str) -> Vec<String> {
        self.multis.get(long).cloned().unwrap_or_default()
    }

    pub fn input_files(&self) -> Result<Vec<String>, String> {
        let mut files = self.positionals.clone();
        if let Some(ref list_path) = self.global.infile_list {
            let f = File::open(list_path)
                .map_err(|e| format!("failed to open infile list {}: {}", list_path, e))?;
            for line in BufReader::new(f).lines() {
                let line = line.map_err(|e| format!("error reading {}: {}", list_path, e))?;
                let t = line.trim();
                if !t.is_empty() {
                    files.push(t.to_string());
                }
            }
        }
        if files.is_empty() {
            files.push("-".to_string());
        }
        Ok(files)
    }
}

/// Split CSV respecting double-quoted items (matches Cobra StringSlice behavior).
pub fn split_csv_arg(s: &str) -> Vec<String> {
    if !s.contains(',') && !s.contains('"') {
        return vec![s.to_string()];
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                out.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

fn global_specs() -> Vec<FlagSpec> {
    vec![
        FlagSpec { short: Some('j'), long: "threads", kind: ArgKind::Value },
        FlagSpec { short: Some('o'), long: "out-file", kind: ArgKind::Value },
        FlagSpec { short: Some('w'), long: "line-width", kind: ArgKind::Value },
        FlagSpec { short: Some('t'), long: "seq-type", kind: ArgKind::Value },
        FlagSpec { short: None, long: "id-regexp", kind: ArgKind::Value },
        FlagSpec { short: None, long: "id-ncbi", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "quiet", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "compress-level", kind: ArgKind::Value },
        FlagSpec { short: None, long: "alphabet-guess-seq-length", kind: ArgKind::Value },
        FlagSpec { short: Some('X'), long: "infile-list", kind: ArgKind::Value },
        FlagSpec { short: Some('h'), long: "help", kind: ArgKind::Bool },
    ]
}

pub fn parse_args(args: &[String], cmd_specs: &[FlagSpec]) -> Result<ParsedArgs, String> {
    let mut parsed = ParsedArgs {
        global: GlobalOpts::default(),
        bools: HashMap::new(),
        values: HashMap::new(),
        multis: HashMap::new(),
        positionals: Vec::new(),
        help: false,
    };

    // Note: command-specific specs take precedence over global short flags (e.g. -q in seq/fx2tab vs -q quiet)
    let gspecs = global_specs();
    let find_long = |name: &str| -> Option<(bool, FlagSpec)> {
        if let Some(s) = cmd_specs.iter().find(|f| f.long == name) {
            return Some((false, s.clone()));
        }
        if let Some(s) = gspecs.iter().find(|f| f.long == name) {
            return Some((true, s.clone()));
        }
        None
    };
    let find_short = |ch: char| -> Option<(bool, FlagSpec)> {
        if let Some(s) = cmd_specs.iter().find(|f| f.short == Some(ch)) {
            return Some((false, s.clone()));
        }
        if let Some(s) = gspecs.iter().find(|f| f.short == Some(ch)) {
            return Some((true, s.clone()));
        }
        if ch == 'q' {
            return Some((true, FlagSpec { short: Some('q'), long: "quiet", kind: ArgKind::Bool }));
        }
        None
    };

    let apply = |parsed: &mut ParsedArgs, is_global: bool, spec: &FlagSpec, val: Option<String>| -> Result<(), String> {
        if spec.long == "help" {
            parsed.help = true;
            return Ok(());
        }
        if is_global {
            match spec.long {
                "threads" => {
                    let v = val.unwrap();
                    let n = v.parse::<usize>().map_err(|_| format!("invalid --threads: {}", v))?;
                    parsed.global.threads = n.max(1);
                }
                "out-file" => parsed.global.out_file = val.unwrap(),
                "line-width" => {
                    let v = val.unwrap();
                    parsed.global.line_width =
                        v.parse::<usize>().map_err(|_| format!("invalid --line-width: {}", v))?;
                }
                "seq-type" => {
                    parsed.global.seq_type = val.unwrap().to_lowercase();
                    parsed.global.seq_type_explicit = true;
                }
                "id-regexp" => parsed.global.id_regexp = val.unwrap(),
                "id-ncbi" => parsed.global.id_ncbi = true,
                "quiet" => parsed.global.quiet = true,
                "compress-level" => {
                    let v = val.unwrap();
                    parsed.global.compress_level = v
                        .parse::<i32>()
                        .map_err(|_| format!("invalid --compress-level: {}", v))?;
                }
                "alphabet-guess-seq-length" => {
                    let v = val.unwrap();
                    parsed.global.alphabet_guess_seq_length = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --alphabet-guess-seq-length: {}", v))?;
                }
                "infile-list" => parsed.global.infile_list = Some(val.unwrap()),
                _ => {}
            }
            return Ok(());
        }
        match spec.kind {
            ArgKind::Bool => {
                parsed.bools.insert(spec.long.to_string(), true);
            }
            ArgKind::Value => {
                parsed.values.insert(spec.long.to_string(), val.unwrap());
            }
            ArgKind::MultiCsv => {
                let items = split_csv_arg(&val.unwrap());
                parsed
                    .multis
                    .entry(spec.long.to_string())
                    .or_default()
                    .extend(items);
            }
        }
        Ok(())
    };

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let a = &args[i];
        if after_dd {
            parsed.positionals.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        if a == "-" || !a.starts_with('-') {
            parsed.positionals.push(a.clone());
            i += 1;
            continue;
        }
        if let Some(rest) = a.strip_prefix("--") {
            let (name, inline_val) = match rest.find('=') {
                Some(eq) => (&rest[..eq], Some(rest[eq + 1..].to_string())),
                None => (rest, None),
            };
            let (is_global, spec) =
                find_long(name).ok_or_else(|| format!("unknown flag: --{}", name))?;
            match spec.kind {
                ArgKind::Bool => {
                    if let Some(v) = inline_val {
                        if v == "false" || v == "0" {
                            if !is_global {
                                parsed.bools.insert(spec.long.to_string(), false);
                            }
                        } else {
                            apply(&mut parsed, is_global, &spec, None)?;
                        }
                    } else {
                        apply(&mut parsed, is_global, &spec, None)?;
                    }
                    i += 1;
                }
                ArgKind::Value | ArgKind::MultiCsv => {
                    let v = if let Some(v) = inline_val {
                        i += 1;
                        v
                    } else {
                        if i + 1 >= args.len() {
                            return Err(format!("flag --{} requires a value", name));
                        }
                        let v = args[i + 1].clone();
                        i += 2;
                        v
                    };
                    apply(&mut parsed, is_global, &spec, Some(v))?;
                }
            }
        } else {
            // Short flag cluster e.g. -rp, -aT, -w60, -j 4
            let chars: Vec<char> = a[1..].chars().collect();
            let mut ci = 0;
            while ci < chars.len() {
                let ch = chars[ci];
                let (is_global, spec) =
                    find_short(ch).ok_or_else(|| format!("unknown shorthand flag: -{}", ch))?;
                match spec.kind {
                    ArgKind::Bool => {
                        apply(&mut parsed, is_global, &spec, None)?;
                        ci += 1;
                    }
                    ArgKind::Value | ArgKind::MultiCsv => {
                        let rest: String = chars[ci + 1..].iter().collect();
                        let v = if !rest.is_empty() {
                            if let Some(stripped) = rest.strip_prefix('=') {
                                stripped.to_string()
                            } else {
                                rest
                            }
                        } else {
                            if i + 1 >= args.len() {
                                return Err(format!("flag -{} requires a value", ch));
                            }
                            i += 1;
                            args[i].clone()
                        };
                        apply(&mut parsed, is_global, &spec, Some(v))?;
                        break;
                    }
                }
            }
            i += 1;
        }
    }

    Ok(parsed)
}
