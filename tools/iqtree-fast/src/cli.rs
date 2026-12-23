use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataTypeArg {
    Auto,
    Dna,
    Aa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceArg {
    Auto,
    Cpu,
    Gpu,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartTreeArg {
    BioNj,
    Random,
    File(PathBuf),
}

#[derive(Debug, Clone)]
pub struct CliArgs {
    pub alignment: PathBuf,
    pub data_type: DataTypeArg,
    pub model: String,
    pub fixed_tree: Option<PathBuf>,
    pub blfix: bool,
    pub start_tree: StartTreeArg,
    pub prefix: Option<PathBuf>,
    pub threads: usize, // 0 = AUTO
    pub seed: u64,
    pub alrt: Option<usize>,
    pub ufboot: Option<usize>,
    pub outgroup: Option<String>,
    pub blmin: f64,
    pub blmax: f64,
    pub epsilon: f64,
    pub device: DeviceArg,
    pub gpu_index: Option<i32>,
    pub quiet: bool,
    pub verbose: u8,
    pub fast: bool,
    pub redo: bool,
    pub no_outfiles: bool,
    pub show_help: bool,
    pub show_version: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            alignment: PathBuf::new(),
            data_type: DataTypeArg::Auto,
            model: "MFP".to_string(),
            fixed_tree: None,
            blfix: false,
            start_tree: StartTreeArg::BioNj,
            prefix: None,
            threads: 1,
            seed: 12345,
            alrt: None,
            ufboot: None,
            outgroup: None,
            blmin: 1e-6,
            blmax: 100.0,
            epsilon: 1e-4,
            device: DeviceArg::Cpu,
            gpu_index: None,
            quiet: false,
            verbose: 0,
            fast: false,
            redo: false,
            no_outfiles: false,
            show_help: false,
            show_version: false,
        }
    }
}

pub const VERSION_STR: &str = "iqtree-fast 0.1.0";

pub fn usage_text() -> &'static str {
    "iqtree-fast 0.1.0 — Clean-room Rust + AVX-512/AVX2 SIMD + Dual CUDA 13/12 ML Phylogenetics\n\
     Drop-in accelerated CLI compatible with core IQ-TREE workflows.\n\n\
     Usage:\n\
       iqtree-fast -s <alignment> [OPTIONS]\n\n\
     Options:\n\
       -s <file>             Input alignment (FASTA or PHYLIP sequential/interleaved)\n\
       -st <DNA|AA>          Sequence data type (default: auto-detect)\n\
       -m <model>            Substitution model:\n\
                               DNA: JC, K2P/K80, F81, HKY, TN/TN93, GTR\n\
                               AA:  LG, WAG, JTT, Dayhoff, Blosum62, Poisson\n\
                               Modifiers: +I, +G, +G4 (+Gk), +F, +FO, +FQ, +FU\n\
                               Model selection: MFP, MF, TEST, TESTONLY (default: MFP)\n\
       -te <tree.nwk>        Evaluate/optimize on fixed user tree topology (no tree search)\n\
       -blfix                Fix branch lengths of user tree (-te)\n\
       -t <file|BIONJ|RANDOM> Starting tree (default: BIONJ)\n\
       -pre <prefix>         Output file prefix (default: input alignment path)\n\
       -nt, -T <N|AUTO>      Number of CPU threads (default: 1)\n\
       -seed <S>             Random number seed (default: 12345)\n\
       -alrt <R>             SH-aLRT branch support replicates\n\
       -bb, -B <R>           Ultrafast bootstrap (RELL) replicates\n\
       -o <taxon>            Outgroup taxon for .treefile rooting\n\
       -blmin <val>          Minimum branch length (default: 1e-6)\n\
       -blmax <val>          Maximum branch length (default: 100.0)\n\
       -me <eps>             Log-likelihood convergence epsilon (default: 1e-4)\n\
       -fast                 Fast NNI tree search\n\
       -redo                 Overwrite existing output files\n\
       -quiet                Suppress stdout progress output\n\
       -v, -vv               Verbose progress output\n\
       --no-outfiles         Do not write .treefile/.iqtree/.log output files\n\
       --device <cpu|gpu|auto> Compute backend (default: cpu)\n\
       --gpu <0|1|...>       Select GPU device index (implies GPU execution)\n\
       --version, -V         Print version and exit\n\
       -h, --help, -?        Print this help message and exit\n"
}

fn next_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    if *i + 1 >= args.len() {
        return Err(format!("Option '{}' requires an argument", flag));
    }
    *i += 1;
    Ok(args[*i].clone())
}

pub fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    let mut cfg = CliArgs::default();
    if args.len() <= 1 {
        cfg.show_help = true;
        return Ok(cfg);
    }

    let mut i = 1usize;
    let mut has_s = false;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" | "-?" => {
                cfg.show_help = true;
                return Ok(cfg);
            }
            "--version" | "-V" | "-version" => {
                cfg.show_version = true;
                return Ok(cfg);
            }
            "-s" => {
                let v = next_val(args, &mut i, a)?;
                cfg.alignment = PathBuf::from(v);
                has_s = true;
            }
            "-st" => {
                let v = next_val(args, &mut i, a)?.to_ascii_uppercase();
                cfg.data_type = match v.as_str() {
                    "DNA" | "NT" | "NUC" => DataTypeArg::Dna,
                    "AA" | "PROTEIN" | "PROT" => DataTypeArg::Aa,
                    other => {
                        return Err(format!(
                            "Unsupported data type '-st {}' (supported: DNA, AA)",
                            other
                        ));
                    }
                };
            }
            "-m" => {
                cfg.model = next_val(args, &mut i, a)?;
            }
            "-te" => {
                let v = next_val(args, &mut i, a)?;
                cfg.fixed_tree = Some(PathBuf::from(v));
            }
            "-blfix" => {
                cfg.blfix = true;
            }
            "-t" => {
                let v = next_val(args, &mut i, a)?;
                let up = v.to_ascii_uppercase();
                cfg.start_tree = if up == "BIONJ" {
                    StartTreeArg::BioNj
                } else if up == "RANDOM" {
                    StartTreeArg::Random
                } else {
                    StartTreeArg::File(PathBuf::from(v))
                };
            }
            "-pre" | "--prefix" => {
                cfg.prefix = Some(PathBuf::from(next_val(args, &mut i, a)?));
            }
            "-nt" | "-T" | "--threads" => {
                let v = next_val(args, &mut i, a)?;
                if v.eq_ignore_ascii_case("AUTO") {
                    cfg.threads = 0;
                } else {
                    let n: usize = v
                        .parse()
                        .map_err(|_| format!("Invalid thread count '{}'", v))?;
                    if n == 0 {
                        return Err("Thread count must be >= 1 or AUTO".to_string());
                    }
                    cfg.threads = n;
                }
            }
            "-seed" | "--seed" => {
                let v = next_val(args, &mut i, a)?;
                cfg.seed = v
                    .parse()
                    .map_err(|_| format!("Invalid integer seed '{}'", v))?;
            }
            "-alrt" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("Invalid -alrt replicates '{}'", v))?;
                cfg.alrt = Some(n);
            }
            "-bb" | "-B" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("Invalid bootstrap replicates '{}'", v))?;
                if n == 0 {
                    return Err("Bootstrap replicates must be >= 1".to_string());
                }
                cfg.ufboot = Some(n);
            }
            "-o" => {
                cfg.outgroup = Some(next_val(args, &mut i, a)?);
            }
            "-blmin" => {
                let v = next_val(args, &mut i, a)?;
                let x: f64 = v
                    .parse()
                    .map_err(|_| format!("Invalid -blmin '{}'", v))?;
                if !(x > 0.0 && x.is_finite()) {
                    return Err("-blmin must be a positive finite number".to_string());
                }
                cfg.blmin = x;
            }
            "-blmax" => {
                let v = next_val(args, &mut i, a)?;
                let x: f64 = v
                    .parse()
                    .map_err(|_| format!("Invalid -blmax '{}'", v))?;
                if !(x > 0.0 && x.is_finite()) {
                    return Err("-blmax must be a positive finite number".to_string());
                }
                cfg.blmax = x;
            }
            "-me" => {
                let v = next_val(args, &mut i, a)?;
                let x: f64 = v.parse().map_err(|_| format!("Invalid -me '{}'", v))?;
                if !(x > 0.0 && x.is_finite()) {
                    return Err("-me must be a positive finite number".to_string());
                }
                cfg.epsilon = x;
            }
            "--device" => {
                let v = next_val(args, &mut i, a)?.to_ascii_lowercase();
                cfg.device = match v.as_str() {
                    "auto" => DeviceArg::Auto,
                    "cpu" => DeviceArg::Cpu,
                    "gpu" | "cuda" => DeviceArg::Gpu,
                    other => {
                        return Err(format!(
                            "Invalid --device '{}' (expected: auto, cpu, gpu)",
                            other
                        ));
                    }
                };
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                let idx: i32 = v
                    .parse()
                    .map_err(|_| format!("Invalid --gpu index '{}'", v))?;
                if idx < 0 {
                    return Err("--gpu index must be >= 0".to_string());
                }
                cfg.gpu_index = Some(idx);
                if cfg.device == DeviceArg::Auto {
                    cfg.device = DeviceArg::Gpu;
                }
            }
            "-quiet" | "--quiet" => {
                cfg.quiet = true;
            }
            "-v" => {
                cfg.verbose = cfg.verbose.max(1);
            }
            "-vv" | "-vvv" => {
                cfg.verbose = 2;
            }
            "-fast" | "--fast" => {
                cfg.fast = true;
            }
            "-redo" | "--redo" => {
                cfg.redo = true;
            }
            "--no-outfiles" => {
                cfg.no_outfiles = true;
            }
            "-p" | "-q" | "-sp" | "-spp" | "-S" => {
                return Err(format!(
                    "Unsupported partitioned analysis option '{}': iqtree-fast v0.1.0 supports single-alignment models only",
                    a
                ));
            }
            "-g" | "-z" | "-con" | "-asr" | "-lmap" | "-b" | "-bo" | "-bc" => {
                return Err(format!(
                    "Unsupported option '{}' in iqtree-fast v0.1.0",
                    a
                ));
            }
            other => {
                return Err(format!("Unknown or unsupported option '{}'", other));
            }
        }
        i += 1;
    }

    if !has_s {
        return Err("Missing required alignment option '-s <alignment>'".to_string());
    }
    if cfg.blmin >= cfg.blmax {
        return Err(format!(
            "-blmin ({}) must be strictly less than -blmax ({})",
            cfg.blmin, cfg.blmax
        ));
    }
    Ok(cfg)
}

impl CliArgs {
    pub fn effective_threads(&self) -> usize {
        if self.threads > 0 {
            return self.threads;
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 64)
    }

    pub fn effective_prefix(&self) -> PathBuf {
        self.prefix
            .clone()
            .unwrap_or_else(|| self.alignment.clone())
    }
}
