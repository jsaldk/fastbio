use std::path::PathBuf;

pub const KALLISTO_VERSION: &str = "0.43.0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strand {
    Unstranded,
    FrStranded,
    RfStranded,
}

#[derive(Debug)]
pub struct IndexArgs {
    pub index_path: PathBuf,
    pub k: u32,
    pub make_unique: bool,
    pub threads: usize,
    pub fasta_files: Vec<PathBuf>,
}

#[derive(Debug)]
pub struct QuantArgs {
    pub index_path: PathBuf,
    pub output_dir: PathBuf,
    pub threads: usize,
    pub single: bool,
    pub fragment_length: Option<f64>,
    pub sd: Option<f64>,
    pub strand: Strand,
    pub bias: bool,
    pub plaintext: bool,
    pub bootstrap_samples: usize,
    pub seed: u64,
    pub pseudobam: bool,
    pub fastq_files: Vec<PathBuf>,
    pub raw_call: String,
}

#[derive(Debug)]
pub struct PseudoArgs {
    pub index_path: PathBuf,
    pub output_dir: PathBuf,
    pub threads: usize,
    pub single: bool,
    pub _fragment_length: Option<f64>,
    pub _sd: Option<f64>,
    pub strand: Strand,
    pub fastq_files: Vec<PathBuf>,
    pub raw_call: String,
}

#[derive(Debug)]
pub struct InspectArgs {
    pub index_path: PathBuf,
    pub gfa_path: Option<PathBuf>,
}

#[derive(Debug)]
pub enum Command {
    Version,
    Cite,
    Help,
    Index(IndexArgs),
    Quant(QuantArgs),
    Pseudo(PseudoArgs),
    Inspect(InspectArgs),
}

pub fn print_usage() {
    eprintln!(
        "kallisto {ver}\n\
\n\
Usage: kallisto <CMD> [arguments] ..\n\
\n\
Where <CMD> can be one of:\n\
\n\
    index         Builds a kallisto index\n\
    quant         Runs the quantification algorithm\n\
    pseudo        Runs the pseudoalignment step\n\
    inspect       Inspects and gives information about a kallisto index\n\
    version       Prints version information\n\
    cite          Prints citation information\n",
        ver = KALLISTO_VERSION
    );
}

pub fn print_index_usage() {
    eprintln!(
        "kallisto {ver}\n\
Builds a kallisto index\n\
\n\
Usage: kallisto index [arguments] FASTA-files\n\
\n\
Required argument:\n\
-i, --index=STRING          Filename for the kallisto index to be constructed\n\
\n\
Optional arguments:\n\
-k, --kmer-size=INT         k-mer (odd) length (default: 31, max value: 31)\n\
    --make-unique           Replace repeated target names with unique names\n\
-t, --threads=INT           Number of threads to use (default: 1)\n",
        ver = KALLISTO_VERSION
    );
}

pub fn print_quant_usage() {
    eprintln!(
        "kallisto {ver}\n\
Computes equivalence classes for reads and quantifies abundances\n\
\n\
Usage: kallisto quant [arguments] FASTQ-files\n\
\n\
Required arguments:\n\
-i, --index=STRING            Filename for the kallisto index to be used for\n\
                              quantification\n\
-o, --output-dir=STRING       Directory to write output to\n\
\n\
Optional arguments:\n\
    --bias                    Perform sequence based bias correction\n\
-b, --bootstrap-samples=INT   Number of bootstrap samples (default: 0)\n\
    --seed=INT                Seed for the bootstrap sampling (default: 42)\n\
    --plaintext               Output plaintext instead of HDF5\n\
    --single                  Quantify single-end reads\n\
    --fr-stranded             Strand specific reads, first read forward\n\
    --rf-stranded             Strand specific reads, first read reverse\n\
-l, --fragment-length=DOUBLE  Estimated average fragment length\n\
-s, --sd=DOUBLE               Estimated standard deviation of fragment length\n\
-t, --threads=INT             Number of threads to use (default: 1)\n\
    --pseudobam               Output pseudoalignments in SAM format to stdout\n",
        ver = KALLISTO_VERSION
    );
}

pub fn print_pseudo_usage() {
    eprintln!(
        "kallisto {ver}\n\
Computes equivalence classes for reads\n\
\n\
Usage: kallisto pseudo [arguments] FASTQ-files\n\
\n\
Required arguments:\n\
-i, --index=STRING            Filename for the kallisto index\n\
-o, --output-dir=STRING       Directory to write output to\n\
\n\
Optional arguments:\n\
    --single                  Quantify single-end reads\n\
    --fr-stranded             Strand specific reads, first read forward\n\
    --rf-stranded             Strand specific reads, first read reverse\n\
-l, --fragment-length=DOUBLE  Estimated average fragment length\n\
-s, --sd=DOUBLE               Estimated standard deviation of fragment length\n\
-t, --threads=INT             Number of threads to use (default: 1)\n",
        ver = KALLISTO_VERSION
    );
}

pub fn print_inspect_usage() {
    eprintln!(
        "kallisto {ver}\n\
\n\
Usage: kallisto inspect INDEX-file\n\
\n\
Optional arguments:\n\
    --gfa=STRING              Filename for GFA output of T-DBG\n",
        ver = KALLISTO_VERSION
    );
}

fn next_opt_val<'a>(
    arg: &'a str,
    long_prefix: &str,
    short_flag: Option<&str>,
    args: &'a [String],
    i: &mut usize,
) -> Result<Option<&'a str>, String> {
    if let Some(rest) = arg.strip_prefix(long_prefix) {
        if let Some(val) = rest.strip_prefix('=') {
            return Ok(Some(val));
        }
        if rest.is_empty() {
            *i += 1;
            if *i >= args.len() {
                return Err(format!("Missing value for option {}", long_prefix));
            }
            return Ok(Some(args[*i].as_str()));
        }
    }
    if let Some(sf) = short_flag {
        if arg == sf {
            *i += 1;
            if *i >= args.len() {
                return Err(format!("Missing value for option {}", sf));
            }
            return Ok(Some(args[*i].as_str()));
        }
        if let Some(rest) = arg.strip_prefix(sf) {
            if !rest.is_empty() {
                return Ok(Some(rest));
            }
        }
    }
    Ok(None)
}

pub fn parse_args(args: &[String]) -> Result<Command, String> {
    if args.len() < 2 {
        return Ok(Command::Help);
    }
    let raw_call = args.join(" ");
    let cmd = args[1].as_str();
    let rest = &args[2..];

    match cmd {
        "version" | "--version" | "-v" => Ok(Command::Version),
        "cite" => Ok(Command::Cite),
        "-h" | "--help" | "help" => Ok(Command::Help),
        "index" => parse_index(rest),
        "quant" => parse_quant(rest, raw_call),
        "pseudo" => parse_pseudo(rest, raw_call),
        "inspect" => parse_inspect(rest),
        other => Err(format!("Unknown command: {}", other)),
    }
}

fn parse_index(args: &[String]) -> Result<Command, String> {
    if args.is_empty() {
        print_index_usage();
        return Err(String::new());
    }
    let mut index_path: Option<PathBuf> = None;
    let mut k: u32 = 31;
    let mut make_unique = false;
    let mut threads: usize = 1;
    let mut fasta_files: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            print_index_usage();
            return Err(String::new());
        } else if a == "--make-unique" {
            make_unique = true;
        } else if let Some(v) = next_opt_val(a, "--index", Some("-i"), args, &mut i)? {
            index_path = Some(PathBuf::from(v));
        } else if let Some(v) = next_opt_val(a, "--kmer-size", Some("-k"), args, &mut i)? {
            k = v
                .parse::<u32>()
                .map_err(|_| format!("Invalid k-mer size: {}", v))?;
        } else if let Some(v) = next_opt_val(a, "--threads", Some("-t"), args, &mut i)? {
            threads = v
                .parse::<usize>()
                .map_err(|_| format!("Invalid thread count: {}", v))?;
        } else if a.starts_with('-') {
            return Err(format!("Unknown option for index: {}", a));
        } else {
            fasta_files.push(PathBuf::from(a));
        }
        i += 1;
    }

    let index_path = index_path.ok_or_else(|| "Error: -i/--index is required".to_string())?;
    if k == 0 || k > 31 || k.is_multiple_of(2) {
        return Err(format!(
            "Error: k-mer size must be an odd integer in [1, 31], got {}",
            k
        ));
    }
    if threads == 0 {
        return Err("Error: threads must be >= 1".to_string());
    }
    if fasta_files.is_empty() {
        return Err("Error: at least one FASTA file is required".to_string());
    }

    Ok(Command::Index(IndexArgs {
        index_path,
        k,
        make_unique,
        threads,
        fasta_files,
    }))
}

fn parse_quant(args: &[String], raw_call: String) -> Result<Command, String> {
    if args.is_empty() {
        print_quant_usage();
        return Err(String::new());
    }
    let mut index_path: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;
    let mut threads: usize = 1;
    let mut single = false;
    let mut fragment_length: Option<f64> = None;
    let mut sd: Option<f64> = None;
    let mut strand = Strand::Unstranded;
    let mut bias = false;
    let mut plaintext = false;
    let mut bootstrap_samples: usize = 0;
    let mut seed: u64 = 42;
    let mut pseudobam = false;
    let mut fastq_files: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            print_quant_usage();
            return Err(String::new());
        } else if a == "--single" {
            single = true;
        } else if a == "--fr-stranded" {
            if strand == Strand::RfStranded {
                return Err("Error: cannot specify both --fr-stranded and --rf-stranded".into());
            }
            strand = Strand::FrStranded;
        } else if a == "--rf-stranded" {
            if strand == Strand::FrStranded {
                return Err("Error: cannot specify both --fr-stranded and --rf-stranded".into());
            }
            strand = Strand::RfStranded;
        } else if a == "--bias" {
            bias = true;
        } else if a == "--plaintext" {
            plaintext = true;
        } else if a == "--pseudobam" {
            pseudobam = true;
        } else if let Some(v) = next_opt_val(a, "--index", Some("-i"), args, &mut i)? {
            index_path = Some(PathBuf::from(v));
        } else if let Some(v) = next_opt_val(a, "--output-dir", Some("-o"), args, &mut i)? {
            output_dir = Some(PathBuf::from(v));
        } else if let Some(v) = next_opt_val(a, "--threads", Some("-t"), args, &mut i)? {
            threads = v
                .parse::<usize>()
                .map_err(|_| format!("Invalid thread count: {}", v))?;
        } else if let Some(v) = next_opt_val(a, "--fragment-length", Some("-l"), args, &mut i)? {
            fragment_length = Some(
                v.parse::<f64>()
                    .map_err(|_| format!("Invalid fragment length: {}", v))?,
            );
        } else if let Some(v) = next_opt_val(a, "--sd", Some("-s"), args, &mut i)? {
            sd = Some(
                v.parse::<f64>()
                    .map_err(|_| format!("Invalid sd: {}", v))?,
            );
        } else if let Some(v) = next_opt_val(a, "--bootstrap-samples", Some("-b"), args, &mut i)? {
            bootstrap_samples = v
                .parse::<usize>()
                .map_err(|_| format!("Invalid bootstrap sample count: {}", v))?;
        } else if let Some(v) = next_opt_val(a, "--seed", None, args, &mut i)? {
            seed = v
                .parse::<u64>()
                .map_err(|_| format!("Invalid seed: {}", v))?;
        } else if a.starts_with('-') {
            return Err(format!("Unknown option for quant: {}", a));
        } else {
            fastq_files.push(PathBuf::from(a));
        }
        i += 1;
    }

    let index_path = index_path.ok_or_else(|| "Error: -i/--index is required".to_string())?;
    let output_dir = output_dir.ok_or_else(|| "Error: -o/--output-dir is required".to_string())?;
    if threads == 0 {
        return Err("Error: threads must be >= 1".to_string());
    }
    if fastq_files.is_empty() {
        return Err("Error: at least one FASTQ file is required".to_string());
    }
    if single {
        if fragment_length.is_none() || sd.is_none() {
            return Err(
                "Error: single-end mode (--single) requires -l/--fragment-length and -s/--sd"
                    .to_string(),
            );
        }
        if fragment_length.unwrap() <= 0.0 || sd.unwrap() <= 0.0 {
            return Err("Error: fragment-length and sd must be positive".to_string());
        }
    } else if !fastq_files.len().is_multiple_of(2) {
        return Err(
            "Error: paired-end mode requires an even number of FASTQ files (use --single for SE)"
                .to_string(),
        );
    }

    Ok(Command::Quant(QuantArgs {
        index_path,
        output_dir,
        threads,
        single,
        fragment_length,
        sd,
        strand,
        bias,
        plaintext,
        bootstrap_samples,
        seed,
        pseudobam,
        fastq_files,
        raw_call,
    }))
}

fn parse_pseudo(args: &[String], raw_call: String) -> Result<Command, String> {
    if args.is_empty() {
        print_pseudo_usage();
        return Err(String::new());
    }
    let mut index_path: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;
    let mut threads: usize = 1;
    let mut single = false;
    let mut fragment_length: Option<f64> = None;
    let mut sd: Option<f64> = None;
    let mut strand = Strand::Unstranded;
    let mut fastq_files: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            print_pseudo_usage();
            return Err(String::new());
        } else if a == "--single" {
            single = true;
        } else if a == "--fr-stranded" {
            if strand == Strand::RfStranded {
                return Err("Error: cannot specify both --fr-stranded and --rf-stranded".into());
            }
            strand = Strand::FrStranded;
        } else if a == "--rf-stranded" {
            if strand == Strand::FrStranded {
                return Err("Error: cannot specify both --fr-stranded and --rf-stranded".into());
            }
            strand = Strand::RfStranded;
        } else if let Some(v) = next_opt_val(a, "--index", Some("-i"), args, &mut i)? {
            index_path = Some(PathBuf::from(v));
        } else if let Some(v) = next_opt_val(a, "--output-dir", Some("-o"), args, &mut i)? {
            output_dir = Some(PathBuf::from(v));
        } else if let Some(v) = next_opt_val(a, "--threads", Some("-t"), args, &mut i)? {
            threads = v
                .parse::<usize>()
                .map_err(|_| format!("Invalid thread count: {}", v))?;
        } else if let Some(v) = next_opt_val(a, "--fragment-length", Some("-l"), args, &mut i)? {
            fragment_length = Some(
                v.parse::<f64>()
                    .map_err(|_| format!("Invalid fragment length: {}", v))?,
            );
        } else if let Some(v) = next_opt_val(a, "--sd", Some("-s"), args, &mut i)? {
            sd = Some(
                v.parse::<f64>()
                    .map_err(|_| format!("Invalid sd: {}", v))?,
            );
        } else if a.starts_with('-') {
            return Err(format!("Unknown option for pseudo: {}", a));
        } else {
            fastq_files.push(PathBuf::from(a));
        }
        i += 1;
    }

    let index_path = index_path.ok_or_else(|| "Error: -i/--index is required".to_string())?;
    let output_dir = output_dir.ok_or_else(|| "Error: -o/--output-dir is required".to_string())?;
    if threads == 0 {
        return Err("Error: threads must be >= 1".to_string());
    }
    if fastq_files.is_empty() {
        return Err("Error: at least one FASTQ file is required".to_string());
    }
    if !single && !fastq_files.len().is_multiple_of(2) {
        return Err(
            "Error: paired-end mode requires an even number of FASTQ files (use --single for SE)"
                .to_string(),
        );
    }

    Ok(Command::Pseudo(PseudoArgs {
        index_path,
        output_dir,
        threads,
        single,
        _fragment_length: fragment_length,
        _sd: sd,
        strand,
        fastq_files,
        raw_call,
    }))
}

fn parse_inspect(args: &[String]) -> Result<Command, String> {
    if args.is_empty() {
        print_inspect_usage();
        return Err(String::new());
    }
    let mut index_path: Option<PathBuf> = None;
    let mut gfa_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            print_inspect_usage();
            return Err(String::new());
        } else if let Some(v) = next_opt_val(a, "--gfa", None, args, &mut i)? {
            gfa_path = Some(PathBuf::from(v));
        } else if a.starts_with('-') {
            return Err(format!("Unknown option for inspect: {}", a));
        } else if index_path.is_none() {
            index_path = Some(PathBuf::from(a));
        } else {
            return Err(format!("Unexpected argument for inspect: {}", a));
        }
        i += 1;
    }

    let index_path = index_path.ok_or_else(|| "Error: INDEX-file is required".to_string())?;
    Ok(Command::Inspect(InspectArgs {
        index_path,
        gfa_path,
    }))
}
