use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

impl SimdMode {
    pub fn as_c_int(self) -> i32 {
        match self {
            SimdMode::Auto => 0,
            SimdMode::Scalar => 1,
            SimdMode::Avx2 => 2,
            SimdMode::Avx512 => 3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub forward_fastq: PathBuf,
    pub reverse_fastq: PathBuf,
    pub output_prefix: PathBuf,
    pub p_value: f64,
    pub min_overlap: usize,
    pub max_assembly_length: usize,
    pub min_assembly_length: usize,
    pub min_trim_length: usize,
    pub quality_threshold: u8,
    pub max_uncalled_base: f64,
    pub test_method: i32,
    pub use_empirical_freqs: bool,
    pub score_method: i32,
    pub phred_base: u8,
    pub memory_bytes: u64,
    pub cap: u8,
    pub threads: usize,
    pub keep_original: bool,
    pub nbase_match: bool,
    pub device: DeviceMode,
    pub simd: SimdMode,
    pub cuda_device: i32,
    pub show_help: bool,
    pub show_version: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            forward_fastq: PathBuf::new(),
            reverse_fastq: PathBuf::new(),
            output_prefix: PathBuf::new(),
            p_value: 0.01,
            min_overlap: 10,
            max_assembly_length: 0,
            min_assembly_length: 50,
            min_trim_length: 1,
            quality_threshold: 0,
            max_uncalled_base: 1.0,
            test_method: 1,
            use_empirical_freqs: true,
            score_method: 2,
            phred_base: 33,
            memory_bytes: 200_000_000,
            cap: 40,
            threads: 1,
            keep_original: false,
            nbase_match: false,
            device: DeviceMode::Cpu,
            simd: SimdMode::Auto,
            cuda_device: 0,
            show_help: false,
            show_version: false,
        }
    }
}

pub fn help_text() -> &'static str {
    "\
pear-fast v0.1.0 (clean-room accelerated drop-in for PEAR v0.9.2)

Usage: pear-fast <options>
Standard (mandatory):
  -f, --forward-fastq         <str>     Forward paired-end FASTQ(.gz) file.
  -r, --reverse-fastq         <str>     Reverse paired-end FASTQ(.gz) file.
  -o, --output                <str>     Output filename prefix.
Optional:
  -p, --p-value               <float>   p-value for statistical test: 0.0001, 0.001, 0.01,
                                        0.05, or 1.0 (disable). (default: 0.01)
  -v, --min-overlap           <int>     Minimum overlap size. (default: 10)
  -m, --max-assembly-length   <int>     Maximum assembled length; 0 disables. (default: 0)
  -n, --min-assembly-length   <int>     Minimum assembled length; 0 disables. (default: 50)
  -t, --min-trim-length       <int>     Minimum read length after quality trimming. (default: 1)
  -q, --quality-threshold     <int>     Quality score threshold for trimming; 0 disables. (default: 0)
  -u, --max-uncalled-base     <float>   Maximal proportion of uncalled bases (0..1). (default: 1)
  -g, --test-method           <int>     Statistical test method: 1 (OES) or 2 (m.a.p). (default: 1)
  -e, --empirical-freqs                 Disable empirical base frequencies (use uniform 0.25).
  -s, --score-method          <int>     Scoring method: 1 (OES), 2 (AS), 3 (no qual). (default: 2)
  -b, --phred-base            <int>     Base PHRED quality score (33 or 64). (default: 33)
  -y, --memory                <str>     Memory budget (e.g. 200M, 1G). (default: 200M)
  -c, --cap                   <int>     Upper bound for merged quality score; 0 disables. (default: 40)
  -j, --threads               <int>     Number of CPU worker threads. (default: 1)
  -k, --keep-original                   Keep original orientation of unassembled reverse reads.
  -z, --nbase                           Treat uncalled bases (N) as matching during alignment.
  -h, --help                            Display this help screen.
  -V, --version                         Display version information.
Acceleration options:
      --device                <str>     Execution backend: cpu, gpu, or auto. (default: cpu)
      --gpu                   <0|1>     Shorthand: 1 enables GPU, 0 forces CPU. (default: 0)
      --simd                  <str>     CPU SIMD mode: auto, avx512, avx2, scalar. (default: auto)
      --cuda-device           <int>     CUDA device ordinal when using GPU. (default: 0)
"
}

fn parse_memory(s: &str) -> Result<u64, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty value for -y/--memory".into());
    }
    let last = trimmed.as_bytes()[trimmed.len() - 1];
    let (num_str, mult) = match last {
        b'k' | b'K' => (&trimmed[..trimmed.len() - 1], 1024u64),
        b'm' | b'M' => (&trimmed[..trimmed.len() - 1], 1024u64 * 1024),
        b'g' | b'G' => (&trimmed[..trimmed.len() - 1], 1024u64 * 1024 * 1024),
        _ => (trimmed, 1u64),
    };
    let v: u64 = num_str
        .parse()
        .map_err(|_| format!("invalid memory value '{s}'"))?;
    v.checked_mul(mult)
        .ok_or_else(|| format!("memory value overflow '{s}'"))
}

fn is_valid_pvalue(p: f64) -> bool {
    const ALLOWED: [f64; 5] = [0.0001, 0.001, 0.01, 0.05, 1.0];
    ALLOWED.iter().any(|&a| (p - a).abs() <= 1e-9)
}

pub fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<Config, String> {
    let args: Vec<String> = iter.into_iter().collect();
    let mut cfg = Config::default();
    let mut has_f = false;
    let mut has_r = false;
    let mut has_o = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-h" || arg == "--help" {
            cfg.show_help = true;
            return Ok(cfg);
        }
        if arg == "-V" || arg == "--version" {
            cfg.show_version = true;
            return Ok(cfg);
        }

        // Split --opt=val or handle short flags with optional attached arg (-ffoo)
        let (flag, inline_val): (&str, Option<&str>) = if let Some(rest) = arg.strip_prefix("--") {
            if let Some(eq) = rest.find('=') {
                (&arg[..2 + eq], Some(&rest[eq + 1..]))
            } else {
                (arg.as_str(), None)
            }
        } else if arg.starts_with('-') && arg.len() > 2 {
            // Short flag with attached value, unless boolean flag bundle like -ek
            let c = arg.as_bytes()[1];
            match c {
                b'f' | b'r' | b'o' | b'p' | b'v' | b'm' | b'n' | b't' | b'q' | b'u' | b'g'
                | b's' | b'b' | b'y' | b'c' | b'j' => (&arg[..2], Some(&arg[2..])),
                _ => {
                    // Check if bundle of boolean flags (-ekz)
                    let mut ok_bundle = true;
                    for &ch in &arg.as_bytes()[1..] {
                        match ch {
                            b'e' => cfg.use_empirical_freqs = false,
                            b'k' => cfg.keep_original = true,
                            b'z' => cfg.nbase_match = true,
                            b'h' => {
                                cfg.show_help = true;
                                return Ok(cfg);
                            }
                            _ => {
                                ok_bundle = false;
                                break;
                            }
                        }
                    }
                    if ok_bundle {
                        i += 1;
                        continue;
                    }
                    return Err(format!("unknown option '{arg}'"));
                }
            }
        } else {
            (arg.as_str(), None)
        };

        let mut next_val = |flag_name: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                Ok(v.to_string())
            } else if i + 1 < args.len() {
                i += 1;
                Ok(args[i].clone())
            } else {
                Err(format!("missing argument for {flag_name}"))
            }
        };

        match flag {
            "-f" | "--forward-fastq" => {
                cfg.forward_fastq = PathBuf::from(next_val(flag)?);
                has_f = true;
            }
            "-r" | "--reverse-fastq" => {
                cfg.reverse_fastq = PathBuf::from(next_val(flag)?);
                has_r = true;
            }
            "-o" | "--output" => {
                cfg.output_prefix = PathBuf::from(next_val(flag)?);
                has_o = true;
            }
            "-p" | "--p-value" => {
                let s = next_val(flag)?;
                let p: f64 = s
                    .parse()
                    .map_err(|_| format!("invalid p-value '{s}'"))?;
                if !is_valid_pvalue(p) {
                    return Err(format!(
                        "invalid p-value '{s}': valid options are 0.0001, 0.001, 0.01, 0.05, 1.0"
                    ));
                }
                cfg.p_value = p;
            }
            "-v" | "--min-overlap" => {
                let s = next_val(flag)?;
                let v: usize = s
                    .parse()
                    .map_err(|_| format!("invalid min-overlap '{s}'"))?;
                if v < 1 {
                    return Err("min-overlap (-v) must be >= 1".into());
                }
                cfg.min_overlap = v;
            }
            "-m" | "--max-assembly-length" => {
                let s = next_val(flag)?;
                cfg.max_assembly_length = s
                    .parse()
                    .map_err(|_| format!("invalid max-assembly-length '{s}'"))?;
            }
            "-n" | "--min-assembly-length" => {
                let s = next_val(flag)?;
                cfg.min_assembly_length = s
                    .parse()
                    .map_err(|_| format!("invalid min-assembly-length '{s}'"))?;
            }
            "-t" | "--min-trim-length" => {
                let s = next_val(flag)?;
                let v: usize = s
                    .parse()
                    .map_err(|_| format!("invalid min-trim-length '{s}'"))?;
                if v < 1 {
                    return Err("min-trim-length (-t) must be >= 1".into());
                }
                cfg.min_trim_length = v;
            }
            "-q" | "--quality-threshold" => {
                let s = next_val(flag)?;
                let v: i32 = s
                    .parse()
                    .map_err(|_| format!("invalid quality-threshold '{s}'"))?;
                if !(0..=93).contains(&v) {
                    return Err(format!("quality-threshold (-q) out of range 0..93: '{s}'"));
                }
                cfg.quality_threshold = v as u8;
            }
            "-u" | "--max-uncalled-base" => {
                let s = next_val(flag)?;
                let u: f64 = s
                    .parse()
                    .map_err(|_| format!("invalid max-uncalled-base '{s}'"))?;
                if !u.is_finite() || !(0.0..=1.0).contains(&u) {
                    return Err(format!("max-uncalled-base (-u) must be in [0, 1]: '{s}'"));
                }
                cfg.max_uncalled_base = u;
            }
            "-g" | "--test-method" => {
                let s = next_val(flag)?;
                let g: i32 = s
                    .parse()
                    .map_err(|_| format!("invalid test-method '{s}'"))?;
                if g != 1 && g != 2 {
                    return Err(format!("test-method (-g) must be 1 or 2, got '{s}'"));
                }
                cfg.test_method = g;
            }
            "-e" | "--empirical-freqs" => {
                if inline_val.is_some() {
                    return Err("option -e/--empirical-freqs takes no argument".into());
                }
                cfg.use_empirical_freqs = false;
            }
            "-s" | "--score-method" => {
                let s = next_val(flag)?;
                let sm: i32 = s
                    .parse()
                    .map_err(|_| format!("invalid score-method '{s}'"))?;
                if !(1..=3).contains(&sm) {
                    return Err(format!("score-method (-s) must be 1, 2, or 3, got '{s}'"));
                }
                cfg.score_method = sm;
            }
            "-b" | "--phred-base" => {
                let s = next_val(flag)?;
                let b: i32 = s
                    .parse()
                    .map_err(|_| format!("invalid phred-base '{s}'"))?;
                if b != 33 && b != 64 {
                    return Err(format!("phred-base (-b) must be 33 or 64, got '{s}'"));
                }
                cfg.phred_base = b as u8;
            }
            "-y" | "--memory" => {
                let s = next_val(flag)?;
                cfg.memory_bytes = parse_memory(&s)?;
            }
            "-c" | "--cap" => {
                let s = next_val(flag)?;
                let c: i32 = s.parse().map_err(|_| format!("invalid cap '{s}'"))?;
                if !(0..=93).contains(&c) {
                    return Err(format!("cap (-c) must be in 0..93, got '{s}'"));
                }
                cfg.cap = c as u8;
            }
            "-j" | "--threads" => {
                let s = next_val(flag)?;
                let j: usize = s
                    .parse()
                    .map_err(|_| format!("invalid threads '{s}'"))?;
                if j < 1 {
                    return Err("threads (-j) must be >= 1".into());
                }
                cfg.threads = j;
            }
            "-k" | "--keep-original" => {
                if inline_val.is_some() {
                    return Err("option -k/--keep-original takes no argument".into());
                }
                cfg.keep_original = true;
            }
            "-z" | "--nbase" => {
                if inline_val.is_some() {
                    return Err("option -z/--nbase takes no argument".into());
                }
                cfg.nbase_match = true;
            }
            "--device" => {
                let s = next_val(flag)?;
                cfg.device = match s.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{s}' (use cpu, gpu, or auto)")),
                };
            }
            "--gpu" => {
                let s = next_val(flag)?;
                cfg.device = match s.as_str() {
                    "0" | "false" | "off" => DeviceMode::Cpu,
                    "1" | "true" | "on" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{s}' (use 0 or 1)")),
                };
            }
            "--simd" => {
                let s = next_val(flag)?;
                cfg.simd = match s.to_ascii_lowercase().as_str() {
                    "auto" => SimdMode::Auto,
                    "scalar" => SimdMode::Scalar,
                    "avx2" => SimdMode::Avx2,
                    "avx512" | "avx-512" => SimdMode::Avx512,
                    _ => {
                        return Err(format!(
                            "invalid --simd '{s}' (use auto, avx512, avx2, or scalar)"
                        ))
                    }
                };
            }
            "--cuda-device" => {
                let s = next_val(flag)?;
                let id: i32 = s
                    .parse()
                    .map_err(|_| format!("invalid --cuda-device '{s}'"))?;
                if id < 0 {
                    return Err("--cuda-device must be >= 0".into());
                }
                cfg.cuda_device = id;
            }
            _ => return Err(format!("unknown option '{arg}'")),
        }
        i += 1;
    }

    if !has_f || !has_r || !has_o {
        return Err(
            "mandatory options -f/--forward-fastq, -r/--reverse-fastq, and -o/--output are required"
                .into(),
        );
    }
    if cfg.max_assembly_length > 0 && cfg.min_assembly_length > cfg.max_assembly_length {
        return Err(format!(
            "min-assembly-length ({}) exceeds max-assembly-length ({})",
            cfg.min_assembly_length, cfg.max_assembly_length
        ));
    }
    Ok(cfg)
}
