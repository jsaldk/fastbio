use std::collections::HashMap;
use std::io;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct GlobalOpts {
    pub compression_level: u32,
    pub create_index: bool,
    pub validation_stringency: String,
    pub verbosity: String,
    pub quiet: bool,
    pub tmp_dir: Option<PathBuf>,
    pub max_records_in_ram: usize,
    pub threads: usize,
}

impl Default for GlobalOpts {
    fn default() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);
        Self {
            compression_level: 5,
            create_index: false,
            validation_stringency: "STRICT".to_string(),
            verbosity: "INFO".to_string(),
            quiet: false,
            tmp_dir: None,
            max_records_in_ram: 500_000,
            threads: default_threads,
        }
    }
}

/// Parsed Picard-style key-value arguments (case-insensitive uppercase keys).
#[derive(Clone, Debug, Default)]
pub struct PicardArgs {
    /// Map from canonical UPPERCASE key -> list of values (preserves order for repeatable keys like INPUT).
    values: HashMap<String, Vec<String>>,
    pub help: bool,
    pub version: bool,
}

impl PicardArgs {
    /// Parse Picard args supporting both legacy `KEY=VALUE` and modern `--KEY VALUE` / `-K VALUE`.
    /// `aliases` maps short or alternate uppercase keys to canonical uppercase keys.
    pub fn parse(raw_args: &[String], aliases: &[(&str, &str)]) -> io::Result<Self> {
        let mut alias_map: HashMap<String, String> = HashMap::new();
        // Global aliases
        for &(k, v) in &[
            ("I", "INPUT"),
            ("O", "OUTPUT"),
            ("M", "METRICS_FILE"),
            ("SO", "SORT_ORDER"),
            ("AS", "ASSUME_SORTED"),
            ("ASO", "ASSUME_SORT_ORDER"),
            ("R", "REFERENCE_SEQUENCE"),
            ("H", "HISTOGRAM_FILE"),
            ("@", "THREADS"),
            ("T", "THREADS"),
        ] {
            alias_map.insert(k.to_string(), v.to_string());
        }
        for &(k, v) in aliases {
            alias_map.insert(k.to_ascii_uppercase(), v.to_ascii_uppercase());
        }

        let canonical = |k: &str| -> String {
            let up = k.to_ascii_uppercase();
            alias_map.get(&up).cloned().unwrap_or(up)
        };

        let mut parsed = PicardArgs::default();
        let mut i = 0;
        while i < raw_args.len() {
            let arg = &raw_args[i];
            if arg == "-h" || arg == "--help" || arg.eq_ignore_ascii_case("HELP=true") {
                parsed.help = true;
                i += 1;
                continue;
            }
            if arg == "--version" || arg == "-version" || arg.eq_ignore_ascii_case("VERSION=true") {
                parsed.version = true;
                i += 1;
                continue;
            }
            // Ignore harmless JVM flags if passed directly
            if is_jvm_flag(arg) {
                i += 1;
                continue;
            }
            // Legacy KEY=VALUE or --KEY=VALUE or -K=VALUE
            if let Some(eq_pos) = arg.find('=') {
                let raw_key = arg[..eq_pos].trim_start_matches('-');
                let val = &arg[eq_pos + 1..];
                let key = canonical(raw_key);
                parsed.values.entry(key).or_default().push(val.to_string());
                i += 1;
                continue;
            }
            // Modern --KEY VALUE or -K VALUE
            if let Some(stripped) = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-')) {
                let key = canonical(stripped);
                // Check if next token is a value or another flag
                if i + 1 < raw_args.len() {
                    let next = &raw_args[i + 1];
                    // If key is a boolean flag and next token looks like another flag, treat as true
                    if (next.starts_with('-') && !looks_like_number(next) && next != "-")
                        || (next.contains('=') && !next.contains('/'))
                    {
                        parsed.values.entry(key).or_default().push("true".to_string());
                        i += 1;
                    } else {
                        parsed.values.entry(key).or_default().push(next.clone());
                        i += 2;
                    }
                } else {
                    parsed.values.entry(key).or_default().push("true".to_string());
                    i += 1;
                }
                continue;
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unrecognized argument: '{}'", arg),
            ));
        }

        Ok(parsed)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.values
            .get(&key.to_ascii_uppercase())
            .and_then(|v| v.last())
            .map(|s| s.as_str())
    }

    pub fn get_all(&self, key: &str) -> Vec<String> {
        self.values
            .get(&key.to_ascii_uppercase())
            .cloned()
            .unwrap_or_default()
    }

    pub fn require_str(&self, key: &str) -> io::Result<String> {
        self.get_str(key).map(|s| s.to_string()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("missing required argument {}", key),
            )
        })
    }

    pub fn require_all(&self, key: &str) -> io::Result<Vec<String>> {
        let v = self.get_all(key);
        if v.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("missing required argument {}", key),
            ));
        }
        Ok(v)
    }

    pub fn get_bool(&self, key: &str, default: bool) -> io::Result<bool> {
        match self.get_str(key) {
            None => Ok(default),
            Some(s) => parse_picard_bool(s).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid boolean for {}: '{}'", key, s),
                )
            }),
        }
    }

    pub fn get_usize(&self, key: &str, default: usize) -> io::Result<usize> {
        match self.get_str(key) {
            None => Ok(default),
            Some(s) => s.parse::<usize>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid integer for {}: '{}'", key, s),
                )
            }),
        }
    }

    pub fn get_u32(&self, key: &str, default: u32) -> io::Result<u32> {
        match self.get_str(key) {
            None => Ok(default),
            Some(s) => s.parse::<u32>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid integer for {}: '{}'", key, s),
                )
            }),
        }
    }

    pub fn get_i32(&self, key: &str, default: i32) -> io::Result<i32> {
        match self.get_str(key) {
            None => Ok(default),
            Some(s) => s.parse::<i32>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid integer for {}: '{}'", key, s),
                )
            }),
        }
    }

    pub fn get_f64(&self, key: &str, default: f64) -> io::Result<f64> {
        match self.get_str(key) {
            None => Ok(default),
            Some(s) => s.parse::<f64>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid float for {}: '{}'", key, s),
                )
            }),
        }
    }

    pub fn global_opts(&self) -> io::Result<GlobalOpts> {
        let mut g = GlobalOpts::default();
        g.compression_level = self.get_u32("COMPRESSION_LEVEL", g.compression_level)?.min(9);
        g.create_index = self.get_bool("CREATE_INDEX", false)?;
        if let Some(s) = self.get_str("VALIDATION_STRINGENCY") {
            g.validation_stringency = s.to_ascii_uppercase();
        }
        if let Some(s) = self.get_str("VERBOSITY") {
            g.verbosity = s.to_ascii_uppercase();
        }
        g.quiet = self.get_bool("QUIET", false)?;
        if let Some(s) = self.get_str("TMP_DIR") {
            if !s.eq_ignore_ascii_case("null") {
                g.tmp_dir = Some(PathBuf::from(s));
            }
        }
        g.max_records_in_ram = self.get_usize("MAX_RECORDS_IN_RAM", g.max_records_in_ram)?.max(1000);
        if let Some(s) = self.get_str("THREADS") {
            let t = s.parse::<usize>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid THREADS: '{}'", s),
                )
            })?;
            g.threads = t.max(1);
        }
        Ok(g)
    }
}

pub fn parse_picard_bool(s: &str) -> Option<bool> {
    if s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("t") || s == "1" || s.eq_ignore_ascii_case("yes") {
        Some(true)
    } else if s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("f") || s == "0" || s.eq_ignore_ascii_case("no") {
        Some(false)
    } else {
        None
    }
}

pub fn is_jvm_flag(arg: &str) -> bool {
    arg.starts_with("-Xmx")
        || arg.starts_with("-Xms")
        || arg.starts_with("-Xss")
        || arg.starts_with("-XX:")
        || arg.starts_with("-D")
        || arg == "-server"
        || arg == "-client"
}

fn looks_like_number(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0] == b'-' && b[1].is_ascii_digit()
}

/// Format command arguments excluding execution-only thread flags so `t=1` and `t=N`
/// produce byte-identical `@PG CL:` and metrics header lines.
pub fn format_deterministic_cmd(subcmd: &str, raw_args: &[String]) -> String {
    let mut kept: Vec<&str> = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        let a = raw_args[i].as_str();
        let up = a.to_ascii_uppercase();
        if up.starts_with("THREADS=")
            || up.starts_with("--THREADS=")
            || up.starts_with("-THREADS=")
            || up.starts_with("-@=")
        {
            i += 1;
            continue;
        }
        if up == "--THREADS" || up == "-THREADS" || up == "-@" || up == "-T" {
            i += 2;
            continue;
        }
        kept.push(a);
        i += 1;
    }
    if kept.is_empty() {
        subcmd.to_string()
    } else {
        format!("{} {}", subcmd, kept.join(" "))
    }
}
