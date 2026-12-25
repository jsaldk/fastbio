//! Command-line interface compatible with FastME 2.1.5 (plus -T/--nb_threads, -P, -pS).

use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataType {
    Matrix,
    Dna(DnaModel),
    Protein(ProteinModel),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DnaModel {
    PDist,
    RySym,
    Ry,
    Jc69,
    K2p,
    F81,
    F84,
    Tn93,
    LogDet,
}

impl DnaModel {
    pub fn name(self) -> &'static str {
        match self {
            DnaModel::PDist => "p-distance",
            DnaModel::RySym => "RY symmetric",
            DnaModel::Ry => "RY",
            DnaModel::Jc69 => "JC69",
            DnaModel::K2p => "K2P",
            DnaModel::F81 => "F81",
            DnaModel::F84 => "F84",
            DnaModel::Tn93 => "TN93",
            DnaModel::LogDet => "LogDet",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let low = s.to_ascii_lowercase();
        match low.as_str() {
            "p" | "p-distance" | "pdist" | "pdistance" => Ok(DnaModel::PDist),
            "y" | "ry_symmetric" | "rysym" | "rys" => Ok(DnaModel::RySym),
            "r" | "ry" => Ok(DnaModel::Ry),
            "j" | "jc69" | "jc" => Ok(DnaModel::Jc69),
            "k" | "k2p" => Ok(DnaModel::K2p),
            "1" | "f81" => Ok(DnaModel::F81),
            "4" | "f84" | "" => Ok(DnaModel::F84),
            "t" | "tn93" => Ok(DnaModel::Tn93),
            "l" | "logdet" => Ok(DnaModel::LogDet),
            _ => Err(format!("-d option: '{}' invalid evolutionary model.", s)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProteinModel {
    PDist,
    F81,
    Lg,
    Wag,
    Jtt,
    Dayhoff,
    DcMut,
    CpRev,
    MtRev,
    RtRev,
    HivB,
    HivW,
    Flu,
    ScoreDist,
}

impl ProteinModel {
    pub fn name(self) -> &'static str {
        match self {
            ProteinModel::PDist => "p-distance",
            ProteinModel::F81 => "F81 like",
            ProteinModel::Lg => "LG",
            ProteinModel::Wag => "WAG",
            ProteinModel::Jtt => "JTT",
            ProteinModel::Dayhoff => "Dayhoff",
            ProteinModel::DcMut => "DCMut",
            ProteinModel::CpRev => "CpREV",
            ProteinModel::MtRev => "MtREV",
            ProteinModel::RtRev => "RtREV",
            ProteinModel::HivB => "HIVb",
            ProteinModel::HivW => "HIVw",
            ProteinModel::Flu => "FLU",
            ProteinModel::ScoreDist => "ScoreDist",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let low = s.to_ascii_lowercase();
        match low.as_str() {
            "p" | "p-distance" | "pdist" | "pdistance" => Ok(ProteinModel::PDist),
            "f" | "f81" | "f81like" => Ok(ProteinModel::F81),
            "l" | "lg" | "" => Ok(ProteinModel::Lg),
            "w" | "wag" => Ok(ProteinModel::Wag),
            "j" | "jtt" => Ok(ProteinModel::Jtt),
            "h" | "dayhoff" => Ok(ProteinModel::Dayhoff),
            "d" | "dcmut" => Ok(ProteinModel::DcMut),
            "c" | "cprev" => Ok(ProteinModel::CpRev),
            "m" | "mtrev" => Ok(ProteinModel::MtRev),
            "r" | "rtrev" => Ok(ProteinModel::RtRev),
            "b" | "hivb" => Ok(ProteinModel::HivB),
            "i" | "hivw" => Ok(ProteinModel::HivW),
            "u" | "flu" => Ok(ProteinModel::Flu),
            "s" | "scoredist" => Ok(ProteinModel::ScoreDist),
            _ => Err(format!("-p option: '{}' invalid evolutionary model.", s)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeMethod {
    BioNj,
    Nj,
    Unj,
    TaxAddBalMe,
    TaxAddOlsMe,
}

impl TreeMethod {
    pub fn name(self) -> &'static str {
        match self {
            TreeMethod::BioNj => "BIONJ",
            TreeMethod::Nj => "NJ",
            TreeMethod::Unj => "UNJ",
            TreeMethod::TaxAddBalMe => "TaxAdd_BalME",
            TreeMethod::TaxAddOlsMe => "TaxAdd_OLSME",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let low = s.to_ascii_lowercase();
        match low.as_str() {
            "i" | "bionj" => Ok(TreeMethod::BioNj),
            "n" | "nj" => Ok(TreeMethod::Nj),
            "u" | "unj" => Ok(TreeMethod::Unj),
            "b" | "taxadd_balme" | "balme" | "bme" => Ok(TreeMethod::TaxAddBalMe),
            "o" | "taxadd_olsme" | "olsme" | "ols" => Ok(TreeMethod::TaxAddOlsMe),
            _ => Err(format!("-m option: '{}' invalid tree building method.", s)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NniMode {
    None,
    BalMe,
    OlsMe,
}

impl NniMode {
    pub fn name(self) -> &'static str {
        match self {
            NniMode::None => "no",
            NniMode::BalMe => "NNI_BalME",
            NniMode::OlsMe => "NNI_OLSME",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let low = s.to_ascii_lowercase();
        match low.as_str() {
            "" | "b" | "balme" | "nni_balme" | "bme" => Ok(NniMode::BalMe),
            "o" | "ols" | "olsme" | "nni_ols" | "nni_olsme" => Ok(NniMode::OlsMe),
            _ => Err(format!("-n option: '{}' invalid NNI mode.", s)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchMode {
    BalLs,
    Ols,
    None,
}

impl BranchMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        let low = s.to_ascii_lowercase();
        match low.as_str() {
            "b" | "balls" | "bal" | "bme" => Ok(BranchMode::BalLs),
            "o" | "ols" => Ok(BranchMode::Ols),
            "n" | "none" => Ok(BranchMode::None),
            _ => Err(format!("-w option: '{}' invalid branch length option.", s)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub input_data: PathBuf,
    pub user_tree: Option<PathBuf>,
    pub output_tree: PathBuf,
    pub output_matrix: Option<PathBuf>,
    pub output_info: PathBuf,
    pub output_boot: Option<PathBuf>,
    pub append: bool,
    pub data_type: DataType,
    pub remove_gap: bool,
    pub empirical_freqs: bool,
    pub gamma_alpha: Option<f64>,
    pub method: TreeMethod,
    pub nni: NniMode,
    pub spr: bool,
    pub branch_mode: BranchMode,
    pub datasets: usize,
    pub bootstrap: usize,
    pub seed: u64,
    pub matrix_only: bool,
    pub precision: usize,
    pub threads: Option<usize>,
    pub verbose: u8,
}

pub enum CliAction {
    Run(Options),
    PrintHelp,
    PrintVersion,
}

pub fn version_string() -> &'static str {
    concat!("fastme-fast ", env!("CARGO_PKG_VERSION"), " (FastME 2.1.5 compatible)")
}

pub fn help_string() -> &'static str {
    concat!(
        "fastme-fast ",
        env!("CARGO_PKG_VERSION"),
        " (FastME 2.1.5 compatible)",
        r#"

SYNOPSIS
	fastme-fast -i input_file [-u user_tree]
	[-o output_tree] [-O output_matrix] [-I output_info] [-B output_boot] [-a]
	[-m method] [-d[model] | -p[model]] [-r] [-e] [-g[alpha]] [-n[NNI]] [-s] [-w branch]
	[-D datasets] [-b replicates] [-z seed] [-c] [-f precision] [-T threads] [-v level] [-V] [-h]

OPTIONS
	-i, --input_data=FILE       Input sequence alignment(s) or distance matrix(ces)
	-u, --user_tree=FILE        Input user tree topology (Newick)
	-o, --output_tree=FILE      Output tree file (default: <input>_fastme_tree.nwk)
	-O, --output_matrix=FILE    Output calculated distance matrix file
	-I, --output_info=FILE      Output run information file (default: <input>_fastme_stat.txt)
	-B, --output_boot=FILE      Output bootstrap trees file
	-a, --append                Append results to existing output files
	-m, --method=METHOD         Tree method: I/BIONJ (default), N/NJ, U/UNJ, B/TaxAdd_BalME, O/TaxAdd_OLSME
	-d[MODEL], --dna[=MODEL]    DNA model: p, Y(RYs), R(RY), J(JC69), K(K2P), 1(F81), 4(F84, default), T(TN93), L(LogDet)
	-p[MODEL], --protein[=MOD]  Protein model: p, F(F81), L(LG, default), W(WAG), J(JTT), h(Dayhoff),
	                            D(DCMut), C(CpREV), M(MtREV), R(RtREV), b(HIVb), I(HIVw), U(FLU), S(ScoreDist)
	-r, --remove_gap            Complete deletion of sites with any gap (default: pairwise deletion)
	-e, --equilibrium           Estimate amino-acid equilibrium frequencies from alignment
	-g[ALPHA], --gamma[=ALPHA]  Gamma rate variation across sites (default alpha=1.0)
	-n[NNI], --nni[=NNI]        NNI topology search: B(BalME, default) or O(OLSME)
	-s, --spr                   SPR topology search (Balanced Minimum Evolution)
	-w, --branch_length=MODE    Branch lengths: B(BalLS, default), O(OLS), n(none)
	-D, --datasets=N            Number of datasets in input file (default: 1)
	-b, --bootstrap=N           Number of bootstrap replicates (default: 0)
	-z, --seed=SEED             Random seed for bootstrap
	-c                          Only compute distance matrix (requires alignment input)
	-f PRECISION                Decimal digits after dot in output (default: 12)
	-T, --nb_threads=N          Number of worker threads (default: Rayon/available cores)
	-v, --verbose=LEVEL         Verbose level [0-3] (default: 0)
	-V, --version               Print version
	-h, --help                  Print this help
"#,
    )
}

fn is_dna_model_token(s: &str) -> bool {
    DnaModel::parse(s).is_ok()
}

fn is_prot_model_token(s: &str) -> bool {
    ProteinModel::parse(s).is_ok()
}

fn is_nni_token(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "b" | "balme" | "nni_balme" | "bme" | "o" | "ols" | "olsme" | "nni_ols" | "nni_olsme"
    )
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<CliAction, String> {
    let argv: Vec<String> = args.into_iter().collect();
    if argv.len() <= 1 {
        return Err("Missing input file (-i). Use -h for usage.".to_string());
    }

    let mut input_data: Option<PathBuf> = None;
    let mut user_tree: Option<PathBuf> = None;
    let mut output_tree: Option<PathBuf> = None;
    let mut output_matrix: Option<PathBuf> = None;
    let mut output_info: Option<PathBuf> = None;
    let mut output_boot: Option<PathBuf> = None;
    let mut append = false;
    let mut data_type = DataType::Matrix;
    let mut remove_gap = false;
    let mut empirical_freqs = false;
    let mut gamma_alpha: Option<f64> = None;
    let mut method = TreeMethod::BioNj;
    let mut nni = NniMode::None;
    let mut spr = false;
    let mut branch_mode = BranchMode::None;
    let mut branch_mode_explicit = false;
    let mut datasets: usize = 1;
    let mut bootstrap: usize = 0;
    let mut seed: u64 = 1;
    let mut matrix_only = false;
    let mut precision: usize = 12;
    let mut threads: Option<usize> = None;
    let mut verbose: u8 = 0;

    let mut i = 1usize;
    while i < argv.len() {
        let arg = &argv[i];
        if arg == "-h" || arg == "--help" {
            return Ok(CliAction::PrintHelp);
        }
        if arg == "-V" || arg == "--version" {
            return Ok(CliAction::PrintVersion);
        }

        // Long options
        if let Some(rest) = arg.strip_prefix("--") {
            let (key, eq_val) = match rest.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (rest, None),
            };
            let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
                if let Some(v) = eq_val {
                    Ok(v.to_string())
                } else if *idx + 1 < argv.len() {
                    *idx += 1;
                    Ok(argv[*idx].clone())
                } else {
                    Err(format!("Option --{} requires an argument.", name))
                }
            };
            match key {
                "input_data" => input_data = Some(PathBuf::from(next_val(&mut i, "input_data")?)),
                "user_tree" => user_tree = Some(PathBuf::from(next_val(&mut i, "user_tree")?)),
                "output_tree" => output_tree = Some(PathBuf::from(next_val(&mut i, "output_tree")?)),
                "output_matrix" => {
                    output_matrix = Some(PathBuf::from(next_val(&mut i, "output_matrix")?))
                }
                "output_info" => output_info = Some(PathBuf::from(next_val(&mut i, "output_info")?)),
                "output_boot" => output_boot = Some(PathBuf::from(next_val(&mut i, "output_boot")?)),
                "append" => append = true,
                "method" => method = TreeMethod::parse(&next_val(&mut i, "method")?)?,
                "dna" => {
                    let m = match eq_val {
                        Some(v) => DnaModel::parse(v)?,
                        None => DnaModel::F84,
                    };
                    data_type = DataType::Dna(m);
                }
                "protein" => {
                    let m = match eq_val {
                        Some(v) => ProteinModel::parse(v)?,
                        None => ProteinModel::Lg,
                    };
                    data_type = DataType::Protein(m);
                }
                "remove_gap" => remove_gap = true,
                "equilibrium" => empirical_freqs = true,
                "gamma" => {
                    let a = match eq_val {
                        Some(v) if !v.is_empty() => parse_positive_f64(v, "--gamma")?,
                        _ => 1.0,
                    };
                    gamma_alpha = Some(a);
                }
                "nni" => {
                    nni = match eq_val {
                        Some(v) => NniMode::parse(v)?,
                        None => NniMode::BalMe,
                    };
                }
                "spr" => spr = true,
                "branch_length" => {
                    branch_mode = BranchMode::parse(&next_val(&mut i, "branch_length")?)?;
                    branch_mode_explicit = true;
                }
                "datasets" => {
                    let v = next_val(&mut i, "datasets")?;
                    datasets = parse_positive_usize(&v, "--datasets")?;
                }
                "bootstrap" => {
                    let v = next_val(&mut i, "bootstrap")?;
                    bootstrap = v
                        .parse::<usize>()
                        .map_err(|_| format!("--bootstrap: '{}' invalid integer.", v))?;
                }
                "seed" => {
                    let v = next_val(&mut i, "seed")?;
                    seed = parse_seed(&v)?;
                }
                "nb_threads" | "threads" => {
                    let v = next_val(&mut i, "nb_threads")?;
                    threads = Some(parse_positive_usize(&v, "--nb_threads")?);
                }
                "verbose" => {
                    let v = next_val(&mut i, "verbose")?;
                    verbose = v
                        .parse::<u8>()
                        .map_err(|_| format!("--verbose: '{}' invalid level.", v))?;
                }
                _ => return Err(format!("Unknown option '--{}'.", key)),
            }
            i += 1;
            continue;
        }

        // Short options
        if let Some(short) = arg.strip_prefix('-') {
            if short.is_empty() {
                return Err("Invalid bare '-' argument.".to_string());
            }
            let bytes = short.as_bytes();
            let flag = bytes[0] as char;
            let attached = &short[1..];

            let require_arg = |idx: &mut usize, f: char| -> Result<String, String> {
                if !attached.is_empty() {
                    Ok(attached.to_string())
                } else if *idx + 1 < argv.len() {
                    *idx += 1;
                    Ok(argv[*idx].clone())
                } else {
                    Err(format!("Option -{} requires an argument.", f))
                }
            };

            match flag {
                'i' => input_data = Some(PathBuf::from(require_arg(&mut i, 'i')?)),
                'u' => user_tree = Some(PathBuf::from(require_arg(&mut i, 'u')?)),
                'o' => output_tree = Some(PathBuf::from(require_arg(&mut i, 'o')?)),
                'O' => output_matrix = Some(PathBuf::from(require_arg(&mut i, 'O')?)),
                'I' => output_info = Some(PathBuf::from(require_arg(&mut i, 'I')?)),
                'B' => output_boot = Some(PathBuf::from(require_arg(&mut i, 'B')?)),
                'a' => {
                    if !attached.is_empty() {
                        return Err(format!("Unexpected argument '{}' for -a.", attached));
                    }
                    append = true;
                }
                'c' => {
                    if !attached.is_empty() {
                        return Err(format!("Unexpected argument '{}' for -c.", attached));
                    }
                    matrix_only = true;
                }
                'r' => {
                    if !attached.is_empty() {
                        return Err(format!("Unexpected argument '{}' for -r.", attached));
                    }
                    remove_gap = true;
                }
                'e' => {
                    if !attached.is_empty() {
                        return Err(format!("Unexpected argument '{}' for -e.", attached));
                    }
                    empirical_freqs = true;
                }
                's' => {
                    if !attached.is_empty() {
                        return Err(format!("Unexpected argument '{}' for -s.", attached));
                    }
                    spr = true;
                }
                'm' => method = TreeMethod::parse(&require_arg(&mut i, 'm')?)?,
                'd' => {
                    let m = if !attached.is_empty() {
                        DnaModel::parse(attached)?
                    } else if i + 1 < argv.len()
                        && !argv[i + 1].starts_with('-')
                        && is_dna_model_token(&argv[i + 1])
                    {
                        i += 1;
                        DnaModel::parse(&argv[i])?
                    } else {
                        DnaModel::F84
                    };
                    data_type = DataType::Dna(m);
                }
                'p' | 'P' => {
                    let m = if !attached.is_empty() {
                        ProteinModel::parse(attached)?
                    } else if i + 1 < argv.len()
                        && !argv[i + 1].starts_with('-')
                        && is_prot_model_token(&argv[i + 1])
                    {
                        i += 1;
                        ProteinModel::parse(&argv[i])?
                    } else {
                        ProteinModel::Lg
                    };
                    data_type = DataType::Protein(m);
                }
                'g' => {
                    let a = if !attached.is_empty() {
                        parse_positive_f64(attached, "-g")?
                    } else if i + 1 < argv.len()
                        && !argv[i + 1].starts_with('-')
                        && argv[i + 1].parse::<f64>().is_ok()
                    {
                        i += 1;
                        parse_positive_f64(&argv[i], "-g")?
                    } else {
                        1.0
                    };
                    gamma_alpha = Some(a);
                }
                'n' => {
                    nni = if !attached.is_empty() {
                        NniMode::parse(attached)?
                    } else if i + 1 < argv.len()
                        && !argv[i + 1].starts_with('-')
                        && is_nni_token(&argv[i + 1])
                    {
                        i += 1;
                        NniMode::parse(&argv[i])?
                    } else {
                        NniMode::BalMe
                    };
                }
                'w' => {
                    branch_mode = BranchMode::parse(&require_arg(&mut i, 'w')?)?;
                    branch_mode_explicit = true;
                }
                'D' => {
                    let val = require_arg(&mut i, 'D')?;
                    if let Ok(n) = val.parse::<usize>() {
                        if n == 0 {
                            return Err("-D option: '0' invalid value for number of datasets.".to_string());
                        }
                        datasets = n;
                    } else if matches!(
                        val.to_ascii_lowercase().as_str(),
                        "p" | "p-distance" | "y" | "r" | "ry" | "j" | "jc69" | "k" | "k2p"
                            | "f81" | "f84" | "t" | "tn93" | "l" | "logdet"
                    ) {
                        data_type = DataType::Dna(DnaModel::parse(&val)?);
                    } else {
                        return Err(format!("-D option: '{}' invalid value for number of datasets.", val));
                    }
                }
                'b' => {
                    let val = require_arg(&mut i, 'b')?;
                    bootstrap = val
                        .parse::<usize>()
                        .map_err(|_| format!("-b option: '{}' invalid bootstrap replicate count.", val))?;
                }
                'z' => {
                    let val = require_arg(&mut i, 'z')?;
                    seed = parse_seed(&val)?;
                }
                'f' => {
                    let val = require_arg(&mut i, 'f')?;
                    let p = val
                        .parse::<usize>()
                        .map_err(|_| format!("-f option: '{}' invalid precision.", val))?;
                    if p > 18 {
                        return Err(format!("-f option: precision {} out of range [0..18].", p));
                    }
                    precision = p;
                }
                'T' => {
                    let val = require_arg(&mut i, 'T')?;
                    threads = Some(parse_positive_usize(&val, "-T")?);
                }
                'v' => {
                    let val = require_arg(&mut i, 'v')?;
                    verbose = val
                        .parse::<u8>()
                        .map_err(|_| format!("-v option: '{}' invalid verbose level.", val))?;
                }
                _ => return Err(format!("Invalid option '-{}'.", flag)),
            }
            i += 1;
            continue;
        }

        return Err(format!("Unexpected positional argument '{}'.", arg));
    }

    let input_data = input_data.ok_or_else(|| "Missing required input file (-i).".to_string())?;
    let input_str = input_data.to_string_lossy();
    let output_tree =
        output_tree.unwrap_or_else(|| PathBuf::from(format!("{}_fastme_tree.nwk", input_str)));
    let output_info =
        output_info.unwrap_or_else(|| PathBuf::from(format!("{}_fastme_stat.txt", input_str)));

    let output_matrix = if matrix_only && output_matrix.is_none() {
        Some(PathBuf::from(format!("{}_fastme_mat.txt", input_str)))
    } else {
        output_matrix
    };

    let output_boot = if bootstrap > 0 && output_boot.is_none() {
        Some(PathBuf::from(format!("{}_fastme_boot.nwk", input_str)))
    } else {
        output_boot
    };

    if matrix_only && data_type == DataType::Matrix {
        return Err("-c requires sequence alignment input (-d or -p).".to_string());
    }
    if bootstrap > 0 && data_type == DataType::Matrix {
        return Err("-b bootstrap requires sequence alignment input (-d or -p).".to_string());
    }

    // Default branch mode matches FastME 2.1.5:
    // - For BioNJ/NJ/UNJ without -w, keep method's native branch lengths unless NNI/SPR runs (which sets BalLS/OLS).
    // - For TaxAdd_BalME without -w, use BalLS.
    // - For TaxAdd_OLSME without -w, use OLS.
    // - For user_tree without -w, use BalLS.
    if !branch_mode_explicit {
        branch_mode = if user_tree.is_some() {
            BranchMode::BalLs
        } else {
            match method {
                TreeMethod::BioNj | TreeMethod::Nj | TreeMethod::Unj => BranchMode::None,
                TreeMethod::TaxAddBalMe => BranchMode::BalLs,
                TreeMethod::TaxAddOlsMe => BranchMode::Ols,
            }
        };
    }

    Ok(CliAction::Run(Options {
        input_data,
        user_tree,
        output_tree,
        output_matrix,
        output_info,
        output_boot,
        append,
        data_type,
        remove_gap,
        empirical_freqs,
        gamma_alpha,
        method,
        nni,
        spr,
        branch_mode,
        datasets,
        bootstrap,
        seed,
        matrix_only,
        precision,
        threads,
        verbose,
    }))
}

fn parse_positive_f64(s: &str, opt: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|_| format!("{} option: '{}' invalid float.", opt, s))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{} option: '{}' must be > 0.", opt, s));
    }
    Ok(v)
}

fn parse_positive_usize(s: &str, opt: &str) -> Result<usize, String> {
    let v = s
        .parse::<usize>()
        .map_err(|_| format!("{} option: '{}' invalid positive integer.", opt, s))?;
    if v == 0 {
        return Err(format!("{} option: '0' must be >= 1.", opt));
    }
    Ok(v)
}

fn parse_seed(s: &str) -> Result<u64, String> {
    if let Ok(v) = s.parse::<u64>() {
        return Ok(v);
    }
    if let Ok(v) = s.parse::<i64>() {
        return Ok(v as u64);
    }
    Err(format!("-z option: '{}' invalid integer seed.", s))
}
