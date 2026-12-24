//! RAxML 8.2.12 drop-in CLI parser + raxml-fast acceleration flags.

use std::env;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdOverride {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    RapidHillClimb,    // -f d (default)
    RapidBootstrapMl,  // -f a
    EvalFixedTree,     // -f e
    DrawBipartitions,  // -f b
    PairwiseDistances, // -f x
    CheckAlignment,    // -f c
    OnlyParsimony,     // -y
}

#[derive(Debug, Clone)]
pub struct CliConfig {
    pub alignment: Option<PathBuf>,
    pub run_id: Option<String>,
    pub work_dir: PathBuf,
    pub model: Option<String>,
    pub algorithm: Algorithm,
    pub parsimony_seed: Option<u64>,
    pub bootstrap_seed: Option<u64>,
    pub num_runs: usize,
    pub threads: usize,
    pub user_tree: Option<PathBuf>,
    pub multi_tree: Option<PathBuf>,
    pub outgroup: Vec<String>,
    pub disable_rate_het: bool, // -V
    pub no_bfgs: bool,          // --no-bfgs
    pub random_start: bool,     // -d
    pub epsilon: Option<f64>,   // -e
    pub num_cat: usize,         // -c (default 25)
    pub init_rearr: Option<usize>, // -i
    pub silent: bool,
    pub no_seq_check: bool,
    pub flag_check: bool,
    pub dna_override: Option<String>, // --JC69, --K80, --HKY85
    pub device: DeviceMode,
    pub simd: SimdOverride,
    pub cuda_lib: Option<String>,
    pub raw_cmdline: String,
    pub show_help: bool,
    pub show_version: bool,
}

pub const VERSION_BANNER: &str = "\n\nThis is raxml-fast version 0.1.0 (RAxML 8.2.12 drop-in compatible).\n";

pub fn print_help() {
    println!(
        r#"
raxml-fast 0.1.0 — Clean-room pure-Rust + C11 AVX-512/AVX2 SIMD + dual CUDA 13/12 GPU
drop-in replacement for RAxML 8.2.12 (Randomized Axelerated Maximum Likelihood).

Usage:
  raxml-fast -s <alignment> -n <run_id> -m <model> [options]

Standard RAxML 8.2.12 Options:
  -s <file>       Alignment file in PHYLIP (sequential/interleaved) or FASTA (.gz supported)
  -n <run_id>     Output run identifier (writes RAxML_*.<run_id>)
  -w <dir>        Output directory (default: current working directory)
  -m <model>      Substitution model:
                    DNA:     GTRGAMMA, GTRGAMMAI, GTRCAT, GTRCATI
                    Protein: PROTGAMMA[I]<MAT>[F], PROTGAMMA<MAT>I[F], PROTCAT[I]<MAT>[F]
                             where <MAT> in {{LG, WAG, JTT, DAYHOFF, BLOSUM62, GTR}}
  -f <alg>        Algorithm:
                    d: rapid hill-climbing ML search (default)
                    a: rapid bootstrap (-x, -N) + best ML tree + bipartition support
                    e: optimize model parameters & branch lengths on fixed tree (-t)
                    b: draw bipartition support onto tree (-t) from multi-tree file (-z)
                    x: compute ML pairwise distances
                    c: check alignment only
  -p <seed>       Random seed for parsimony starting tree
  -x <seed>       Random seed for rapid bootstrapping (-f a)
  -b <seed>       Random seed for standard bootstrapping
  -# / -N <n>     Number of ML runs or bootstrap replicates (default: 1)
  -T <threads>    Number of CPU threads (default: 1)
  -t <file>       User input tree in Newick format
  -z <file>       Multiple trees file (Newick, one per line) for -f b
  -o <taxa>       Comma-separated outgroup taxon name(s)
  -e <eps>        Log-likelihood optimization epsilon
  -c <cats>       Number of CAT rate categories (default: 25)
  -i <setting>    Initial rearrangement radius
  -d              Start from random tree instead of parsimony tree
  -y              Compute parsimony starting tree only and exit
  -V              Disable rate heterogeneity (CAT without gamma)
  --no-bfgs       Use coordinate Brent instead of BFGS for GTR rate optimization
  --JC69|--K80|--HKY85  Constrained DNA substitution models
  --silent        Suppress non-essential warnings
  --no-seq-check  Skip identical/undetermined sequence warnings
  --flag-check    Validate CLI flags and exit
  -v / --version  Print version information
  -h / --help     Print this help message

Acceleration Options (raxml-fast extensions):
  --device <cpu|gpu|auto>   Compute backend (default: cpu; 0 MiB VRAM, zero CUDA dlopen)
  --gpu <0|1>               Shorthand for --device cpu (0) or --device gpu (1)
  --simd <auto|scalar|avx2|avx512>  Force CPU SIMD dispatch level
  --cuda-lib <path>         Explicit path to libraxml_fast_cuda.so
"#
    );
}

impl CliConfig {
    pub fn parse_from_env() -> Result<Self, String> {
        let args: Vec<String> = env::args().collect();
        Self::parse_args(&args)
    }

    pub fn parse_args(args: &[String]) -> Result<Self, String> {
        let raw_cmdline = args.join(" ");
        let mut cfg = CliConfig {
            alignment: None,
            run_id: None,
            work_dir: env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            model: None,
            algorithm: Algorithm::RapidHillClimb,
            parsimony_seed: None,
            bootstrap_seed: None,
            num_runs: 1,
            threads: 1,
            user_tree: None,
            multi_tree: None,
            outgroup: Vec::new(),
            disable_rate_het: false,
            no_bfgs: false,
            random_start: false,
            epsilon: None,
            num_cat: 25,
            init_rearr: None,
            silent: false,
            no_seq_check: false,
            flag_check: false,
            dna_override: None,
            device: DeviceMode::Cpu, // Pure CPU by default!
            simd: SimdOverride::Auto,
            cuda_lib: env::var("RAXML_FAST_CUDA_LIB").ok(),
            raw_cmdline,
            show_help: false,
            show_version: false,
        };

        if let Ok(s) = env::var("RAXML_FAST_SIMD") {
            cfg.simd = parse_simd(&s)?;
        }

        if args.len() <= 1 {
            cfg.show_help = true;
            return Ok(cfg);
        }

        let mut i = 1usize;
        while i < args.len() {
            let a = args[i].as_str();
            let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
                *idx += 1;
                if *idx >= args.len() {
                    return Err(format!("Error: option {flag} requires an argument"));
                }
                Ok(args[*idx].clone())
            };

            match a {
                "-h" | "--help" => {
                    cfg.show_help = true;
                    return Ok(cfg);
                }
                "-v" | "--version" => {
                    cfg.show_version = true;
                    return Ok(cfg);
                }
                "-s" => cfg.alignment = Some(PathBuf::from(next_val(&mut i, "-s")?)),
                "-n" => cfg.run_id = Some(next_val(&mut i, "-n")?),
                "-w" => cfg.work_dir = PathBuf::from(next_val(&mut i, "-w")?),
                "-m" => cfg.model = Some(next_val(&mut i, "-m")?),
                "-f" => {
                    let v = next_val(&mut i, "-f")?;
                    cfg.algorithm = match v.as_str() {
                        "d" | "o" => Algorithm::RapidHillClimb,
                        "a" => Algorithm::RapidBootstrapMl,
                        "e" => Algorithm::EvalFixedTree,
                        "b" => Algorithm::DrawBipartitions,
                        "x" => Algorithm::PairwiseDistances,
                        "c" => Algorithm::CheckAlignment,
                        other => return Err(format!("Error: unsupported algorithm -f {other}")),
                    };
                }
                "-p" => {
                    let v = next_val(&mut i, "-p")?;
                    let seed: u64 = v
                        .parse()
                        .map_err(|_| format!("Error: invalid parsimony seed -p {v}"))?;
                    if seed == 0 {
                        return Err("Error: random seed -p must be > 0".to_string());
                    }
                    cfg.parsimony_seed = Some(seed);
                }
                "-x" | "-b" => {
                    let v = next_val(&mut i, a)?;
                    let seed: u64 = v
                        .parse()
                        .map_err(|_| format!("Error: invalid bootstrap seed {a} {v}"))?;
                    if seed == 0 {
                        return Err(format!("Error: random seed {a} must be > 0"));
                    }
                    cfg.bootstrap_seed = Some(seed);
                }
                "-#" | "-N" => {
                    let v = next_val(&mut i, a)?;
                    let n: usize = v
                        .parse()
                        .map_err(|_| format!("Error: invalid replicate/run count {a} {v}"))?;
                    if n == 0 {
                        return Err(format!("Error: count for {a} must be >= 1"));
                    }
                    cfg.num_runs = n;
                }
                "-T" => {
                    let v = next_val(&mut i, "-T")?;
                    let t: usize = v
                        .parse()
                        .map_err(|_| format!("Error: invalid thread count -T {v}"))?;
                    if t == 0 {
                        return Err("Error: thread count -T must be >= 1".to_string());
                    }
                    cfg.threads = t;
                }
                "-t" => cfg.user_tree = Some(PathBuf::from(next_val(&mut i, "-t")?)),
                "-z" => cfg.multi_tree = Some(PathBuf::from(next_val(&mut i, "-z")?)),
                "-o" => {
                    let v = next_val(&mut i, "-o")?;
                    cfg.outgroup = v
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
                "-e" => {
                    let v = next_val(&mut i, "-e")?;
                    let eps: f64 = v
                        .parse()
                        .map_err(|_| format!("Error: invalid epsilon -e {v}"))?;
                    if !(eps > 0.0 && eps.is_finite()) {
                        return Err("Error: epsilon -e must be positive and finite".to_string());
                    }
                    cfg.epsilon = Some(eps);
                }
                "-c" => {
                    let v = next_val(&mut i, "-c")?;
                    cfg.num_cat = v
                        .parse()
                        .map_err(|_| format!("Error: invalid category count -c {v}"))?;
                }
                "-i" => {
                    let v = next_val(&mut i, "-i")?;
                    cfg.init_rearr = Some(
                        v.parse()
                            .map_err(|_| format!("Error: invalid rearrangement setting -i {v}"))?,
                    );
                }
                "-V" => cfg.disable_rate_het = true,
                "-d" => cfg.random_start = true,
                "-y" => cfg.algorithm = Algorithm::OnlyParsimony,
                "--no-bfgs" => cfg.no_bfgs = true,
                "--silent" => cfg.silent = true,
                "--no-seq-check" => cfg.no_seq_check = true,
                "--flag-check" => cfg.flag_check = true,
                "--JC69" => cfg.dna_override = Some("JC69".to_string()),
                "--K80" => cfg.dna_override = Some("K80".to_string()),
                "--HKY85" => cfg.dna_override = Some("HKY85".to_string()),
                "--print-identical-sequences" | "--mesquite" | "-D" | "-F" | "-k" | "-O" | "-u"
                | "-U" | "-X" => {}
                "--device" => {
                    let v = next_val(&mut i, "--device")?;
                    cfg.device = parse_device(&v)?;
                }
                s if s.starts_with("--device=") => {
                    cfg.device = parse_device(&s["--device=".len()..])?;
                }
                "--gpu" => {
                    let v = next_val(&mut i, "--gpu")?;
                    cfg.device = match v.as_str() {
                        "1" | "true" | "on" | "yes" => DeviceMode::Gpu,
                        "0" | "false" | "off" | "no" => DeviceMode::Cpu,
                        _ => return Err(format!("Error: invalid --gpu value '{v}' (use 0 or 1)")),
                    };
                }
                s if s.starts_with("--gpu=") => {
                    let v = &s["--gpu=".len()..];
                    cfg.device = match v {
                        "1" | "true" | "on" | "yes" => DeviceMode::Gpu,
                        "0" | "false" | "off" | "no" => DeviceMode::Cpu,
                        _ => return Err(format!("Error: invalid --gpu value '{v}' (use 0 or 1)")),
                    };
                }
                "--simd" => {
                    let v = next_val(&mut i, "--simd")?;
                    cfg.simd = parse_simd(&v)?;
                }
                s if s.starts_with("--simd=") => {
                    cfg.simd = parse_simd(&s["--simd=".len()..])?;
                }
                "--cuda-lib" => {
                    cfg.cuda_lib = Some(next_val(&mut i, "--cuda-lib")?);
                }
                s if s.starts_with("--cuda-lib=") => {
                    cfg.cuda_lib = Some(s["--cuda-lib=".len()..].to_string());
                }
                other => {
                    return Err(format!("Error: unrecognized option '{other}'"));
                }
            }
            i += 1;
        }

        if cfg.flag_check {
            return Ok(cfg);
        }

        // Validate required flags per algorithm
        if cfg.run_id.is_none() {
            return Err("Error: please specify a run ID for this run with -n".to_string());
        }
        if cfg.model.is_none() && cfg.algorithm != Algorithm::DrawBipartitions {
            return Err(
                "Error: please specify a substitution model for this run with -m".to_string(),
            );
        }
        match cfg.algorithm {
            Algorithm::DrawBipartitions => {
                if cfg.user_tree.is_none() {
                    return Err("Error: -f b requires a target tree via -t".to_string());
                }
                if cfg.multi_tree.is_none() {
                    return Err("Error: -f b requires a multiple-trees file via -z".to_string());
                }
            }
            Algorithm::EvalFixedTree => {
                if cfg.alignment.is_none() {
                    return Err(
                        "Error: please specify an alignment for this run with -s".to_string()
                    );
                }
                if cfg.user_tree.is_none() {
                    return Err("Error: -f e requires an input tree via -t".to_string());
                }
            }
            Algorithm::RapidBootstrapMl => {
                if cfg.alignment.is_none() {
                    return Err(
                        "Error: please specify an alignment for this run with -s".to_string()
                    );
                }
                if cfg.bootstrap_seed.is_none() {
                    return Err(
                        "Error: -f a requires a rapid bootstrap random seed via -x".to_string()
                    );
                }
                if cfg.parsimony_seed.is_none() {
                    return Err("Error: -f a requires a parsimony random seed via -p".to_string());
                }
            }
            Algorithm::RapidHillClimb | Algorithm::PairwiseDistances | Algorithm::OnlyParsimony => {
                if cfg.alignment.is_none() {
                    return Err(
                        "Error: please specify an alignment for this run with -s".to_string()
                    );
                }
                if cfg.user_tree.is_none() && cfg.parsimony_seed.is_none() {
                    return Err(
                        "Error: please specify a random number seed via -p (or a starting tree via -t)"
                            .to_string(),
                    );
                }
            }
            Algorithm::CheckAlignment => {
                if cfg.alignment.is_none() {
                    return Err(
                        "Error: please specify an alignment for this run with -s".to_string()
                    );
                }
            }
        }

        Ok(cfg)
    }
}

fn parse_device(v: &str) -> Result<DeviceMode, String> {
    match v.to_ascii_lowercase().as_str() {
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu),
        "auto" => Ok(DeviceMode::Auto),
        _ => Err(format!(
            "Error: invalid --device '{v}' (expected cpu, gpu, or auto)"
        )),
    }
}

fn parse_simd(v: &str) -> Result<SimdOverride, String> {
    match v.to_ascii_lowercase().as_str() {
        "auto" => Ok(SimdOverride::Auto),
        "scalar" => Ok(SimdOverride::Scalar),
        "avx2" => Ok(SimdOverride::Avx2),
        "avx512" | "avx-512" => Ok(SimdOverride::Avx512),
        _ => Err(format!(
            "Error: invalid --simd '{v}' (expected auto, scalar, avx2, or avx512)"
        )),
    }
}
