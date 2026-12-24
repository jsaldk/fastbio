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

#[derive(Debug, Clone)]
pub struct Config {
    pub in_file: PathBuf,
    pub out_file: PathBuf,
    pub abd_file: Option<PathBuf>,
    pub min_contig: usize,
    pub max_p: f32,
    pub min_s: f32,
    pub max_edges: usize,
    pub p_tnf: f32,
    pub no_add: bool,
    pub cv_ext: bool,
    pub min_cv: f32,
    pub min_cv_sum: f32,
    pub min_cls_size: usize,
    pub num_threads: usize,
    pub only_label: bool,
    pub save_cls: bool,
    pub unbinned: bool,
    pub no_bin_out: bool,
    pub seed: u64,
    pub debug: bool,
    pub verbose: bool,
    pub device: DeviceMode,
    pub gpu_id: i32,
    pub simd: SimdMode,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            in_file: PathBuf::new(),
            out_file: PathBuf::new(),
            abd_file: None,
            min_contig: 2500,
            max_p: 95.0,
            min_s: 60.0,
            max_edges: 200,
            p_tnf: 0.0,
            no_add: false,
            cv_ext: false,
            min_cv: 1.0,
            min_cv_sum: 1.0,
            min_cls_size: 200_000,
            num_threads: 0,
            only_label: false,
            save_cls: false,
            unbinned: false,
            no_bin_out: false,
            seed: 0,
            debug: false,
            verbose: false,
            device: DeviceMode::Cpu,
            gpu_id: 0,
            simd: SimdMode::Auto,
        }
    }
}

pub enum CliAction {
    Run(Config),
    Help,
    Version,
}

pub fn print_help() {
    println!(
        "metabat2-fast v0.1.0 (drop-in MetaBAT 2 v2.11.2 compatible)\n\
         Metagenome Binning based on Abundance and Tetranucleotide frequency\n\n\
         Allowed options:\n\
           -h [ --help ]                     produce help message\n\
           --version                         print version information\n\
           -i [ --inFile ] arg               Contigs in (gzipped) fasta file format [Mandatory]\n\
           -o [ --outFile ] arg              Base file name and path for each bin [Mandatory]\n\
           -a [ --abdFile ] arg              Depth/abundance file (tab delimited) [Optional]\n\
           -m [ --minContig ] arg (=2500)    Minimum size of a contig for binning (>=1500)\n\
           --maxP arg (=95)                  Percentage of good contigs considered for binning\n\
           --minS arg (=60)                  Minimum score of an edge for binning (1..99)\n\
           --maxEdges arg (=200)             Maximum number of edges per node\n\
           --pTNF arg (=0)                   TNF probability cutoff (0: auto)\n\
           --noAdd                           Disable lost/small contig recruitment\n\
           --cvExt                           External coverage file without variance columns\n\
           -x [ --minCV ] arg (=1)           Minimum mean coverage per library\n\
           --minCVSum arg (=1)               Minimum total effective mean coverage\n\
           -s [ --minClsSize ] arg (=200000) Minimum size of a bin as output (bp)\n\
           -t [ --numThreads ] arg (=0)      Number of threads (0: auto)\n\
           -l [ --onlyLabel ]                Output only contig names without sequences\n\
           --saveCls                         Save cluster memberships matrix\n\
           --unbinned                        Write unbinned contigs to [outFile].unbinned.fa\n\
           --noBinOut                        Do not write individual bin files\n\
           --seed arg (=0)                   Random seed for exact reproducibility\n\
           -d [ --debug ]                    Debug output\n\
           -v [ --verbose ]                  Verbose output\n\n\
         Acceleration options (extensions):\n\
           --device cpu|gpu|auto (=cpu)      Execution backend (default: pure CPU, 0 MiB VRAM)\n\
           --gpu 0|1                         Shorthand for --device cpu / --device gpu\n\
           --gpu-id arg (=0)                 CUDA device ordinal\n\
           --simd auto|scalar|avx2|avx512    CPU SIMD dispatch mode (default: auto)"
    );
}

pub fn print_version() {
    println!("metabat2-fast 0.1.0 (MetaBAT 2 v2.11.2 CLI-compatible)");
}

fn next_val(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    if *idx + 1 >= args.len() {
        return Err(format!("Missing value for option {flag}"));
    }
    *idx += 1;
    Ok(args[*idx].clone())
}

fn split_eq(arg: &str) -> (&str, Option<&str>) {
    if let Some(pos) = arg.find('=') {
        (&arg[..pos], Some(&arg[pos + 1..]))
    } else {
        (arg, None)
    }
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    let mut cfg = Config::default();
    let mut has_in = false;
    let mut has_out = false;

    let mut i = 1usize;
    while i < args.len() {
        let raw = &args[i];
        let (flag, eq_val) = split_eq(raw);

        macro_rules! take_val {
            () => {
                match eq_val {
                    Some(v) => v.to_string(),
                    None => next_val(args, &mut i, flag)?,
                }
            };
        }

        match flag {
            "-h" | "--help" => return Ok(CliAction::Help),
            "--version" | "-V" => return Ok(CliAction::Version),
            "-i" | "--inFile" => {
                cfg.in_file = PathBuf::from(take_val!());
                has_in = true;
            }
            "-o" | "--outFile" => {
                cfg.out_file = PathBuf::from(take_val!());
                has_out = true;
            }
            "-a" | "--abdFile" => {
                cfg.abd_file = Some(PathBuf::from(take_val!()));
            }
            "-m" | "--minContig" => {
                let v = take_val!();
                cfg.min_contig = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --minContig value: {v}"))?;
            }
            "--maxP" => {
                let v = take_val!();
                cfg.max_p = v
                    .parse::<f32>()
                    .map_err(|_| format!("Invalid --maxP value: {v}"))?;
            }
            "--minS" => {
                let v = take_val!();
                cfg.min_s = v
                    .parse::<f32>()
                    .map_err(|_| format!("Invalid --minS value: {v}"))?;
            }
            "--maxEdges" => {
                let v = take_val!();
                cfg.max_edges = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --maxEdges value: {v}"))?;
            }
            "--pTNF" => {
                let v = take_val!();
                cfg.p_tnf = v
                    .parse::<f32>()
                    .map_err(|_| format!("Invalid --pTNF value: {v}"))?;
            }
            "--noAdd" => cfg.no_add = true,
            "--cvExt" => cfg.cv_ext = true,
            "-x" | "--minCV" => {
                let v = take_val!();
                cfg.min_cv = v
                    .parse::<f32>()
                    .map_err(|_| format!("Invalid --minCV value: {v}"))?;
            }
            "--minCVSum" => {
                let v = take_val!();
                cfg.min_cv_sum = v
                    .parse::<f32>()
                    .map_err(|_| format!("Invalid --minCVSum value: {v}"))?;
            }
            "-s" | "--minClsSize" => {
                let v = take_val!();
                cfg.min_cls_size = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --minClsSize value: {v}"))?;
            }
            "-t" | "--numThreads" => {
                let v = take_val!();
                cfg.num_threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --numThreads value: {v}"))?;
            }
            "-l" | "--onlyLabel" => cfg.only_label = true,
            "--saveCls" => cfg.save_cls = true,
            "--unbinned" => cfg.unbinned = true,
            "--noBinOut" => cfg.no_bin_out = true,
            "--seed" => {
                let v = take_val!();
                cfg.seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("Invalid --seed value: {v}"))?;
            }
            "-d" | "--debug" => cfg.debug = true,
            "-v" | "--verbose" => cfg.verbose = true,
            "--device" => {
                let v = take_val!().to_ascii_lowercase();
                cfg.device = match v.as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("Invalid --device value: {v} (expected cpu|gpu|auto)")),
                };
            }
            "--gpu" => {
                let v = take_val!().to_ascii_lowercase();
                cfg.device = match v.as_str() {
                    "0" | "false" | "off" | "no" => DeviceMode::Cpu,
                    "1" | "true" | "on" | "yes" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("Invalid --gpu value: {v} (expected 0|1|auto)")),
                };
            }
            "--gpu-id" => {
                let v = take_val!();
                cfg.gpu_id = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid --gpu-id value: {v}"))?;
                if cfg.gpu_id < 0 {
                    return Err("--gpu-id must be >= 0".to_string());
                }
            }
            "--simd" => {
                let v = take_val!().to_ascii_lowercase();
                cfg.simd = match v.as_str() {
                    "auto" => SimdMode::Auto,
                    "scalar" => SimdMode::Scalar,
                    "avx2" => SimdMode::Avx2,
                    "avx512" | "avx-512" => SimdMode::Avx512,
                    _ => {
                        return Err(format!(
                            "Invalid --simd value: {v} (expected auto|scalar|avx2|avx512)"
                        ))
                    }
                };
            }
            other => {
                return Err(format!("Unknown option: {other}"));
            }
        }
        i += 1;
    }

    if !has_in {
        return Err("[Error!] There was no --inFile specified".to_string());
    }
    if !has_out {
        return Err("[Error!] There was no --outFile specified".to_string());
    }
    if cfg.min_contig < 1500 {
        return Err("[Error!] Contig length < 1500 is not allowed to be used for binning.".to_string());
    }
    if !(1.0..=99.0).contains(&cfg.min_s) {
        return Err("[Error!] --minS must be between 1 and 99.".to_string());
    }
    if !(1.0..=100.0).contains(&cfg.max_p) {
        return Err("[Error!] --maxP must be between 1 and 100.".to_string());
    }
    if cfg.max_edges == 0 {
        return Err("[Error!] --maxEdges must be >= 1.".to_string());
    }
    if cfg.p_tnf < 0.0 || cfg.p_tnf > 100.0 {
        return Err("[Error!] --pTNF must be between 0 and 100.".to_string());
    }
    if cfg.min_cv < 0.0 || cfg.min_cv_sum < 0.0 {
        return Err("[Error!] --minCV and --minCVSum must be >= 0.".to_string());
    }

    Ok(CliAction::Run(cfg))
}
