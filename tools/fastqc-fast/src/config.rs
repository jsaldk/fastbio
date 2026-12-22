use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_ADAPTERS_TXT: &str = include_str!("../data/adapter_list.txt");
pub const DEFAULT_CONTAMINANTS_TXT: &str = include_str!("../data/contaminant_list.txt");
pub const DEFAULT_LIMITS_TXT: &str = include_str!("../data/limits.txt");

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SeqFormat {
    Auto,
    Fastq,
    Sam,
    Bam,
    SamMapped,
    BamMapped,
}

#[derive(Clone, Debug)]
pub struct AdapterDef {
    pub name: String,
    pub seq: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct ContaminantDef {
    pub name: String,
    pub seq: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct Limits {
    params: HashMap<String, f64>,
}

impl Limits {
    pub fn default_limits() -> Self {
        let mut s = Self {
            params: HashMap::new(),
        };
        s.load_str(DEFAULT_LIMITS_TXT);
        s
    }

    pub fn load_str(&mut self, text: &str) {
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 3 {
                continue;
            }
            if let Ok(val) = parts[2].parse::<f64>() {
                let key = format!("{}:{}", parts[0], parts[1]);
                self.params.insert(key, val);
            }
        }
    }

    pub fn get(&self, module: &str, level: &str) -> f64 {
        let key = format!("{}:{}", module, level);
        *self.params.get(&key).unwrap_or(&0.0)
    }

    pub fn is_ignored(&self, module: &str) -> bool {
        self.get(module, "ignore") > 0.0
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub inputs: Vec<String>,
    pub outdir: Option<PathBuf>,
    pub extract: bool,
    pub format: SeqFormat,
    pub threads: usize,
    pub kmer_size: usize,
    pub quiet: bool,
    pub nogroup: bool,
    pub expgroup: bool,
    pub casava: bool,
    pub nofilter: bool,
    pub show_version: bool,
    pub show_help: bool,
    pub adapters: Vec<AdapterDef>,
    pub is_default_adapters: bool,
    pub contaminants: Vec<ContaminantDef>,
    pub limits: Limits,
}

pub fn parse_tab_list(text: &str) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches(&['\r', '\n'][..]);
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        // FastQC splits on `\t+`
        let parts: Vec<&str> = line.split('\t').filter(|s| !s.is_empty()).collect();
        if parts.len() != 2 {
            continue;
        }
        let name = parts[0].to_string();
        let seq = parts[1].trim().to_ascii_uppercase().into_bytes();
        if !seq.is_empty() {
            out.push((name, seq));
        }
    }
    out
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Config, String> {
    let mut inputs = Vec::new();
    let mut outdir: Option<PathBuf> = None;
    let mut extract = false;
    let mut format = SeqFormat::Auto;
    let mut threads: usize = 1;
    let mut kmer_size: usize = 7;
    let mut quiet = false;
    let mut nogroup = false;
    let mut expgroup = false;
    let mut casava = false;
    let mut nofilter = false;
    let mut show_version = false;
    let mut show_help = false;
    let mut adapters_file: Option<PathBuf> = None;
    let mut contaminants_file: Option<PathBuf> = None;
    let mut limits_file: Option<PathBuf> = None;

    let args_vec: Vec<String> = args.into_iter().collect();
    let mut i = 1; // skip argv[0]
    while i < args_vec.len() {
        let a = &args_vec[i];
        if a == "--" {
            i += 1;
            while i < args_vec.len() {
                inputs.push(args_vec[i].clone());
                i += 1;
            }
            break;
        }
        if a == "-" {
            inputs.push("stdin".to_string());
            i += 1;
            continue;
        }
        if a.starts_with("-D") {
            // Accept Java-style -D flags silently for wrapper compatibility
            i += 1;
            continue;
        }
        let (flag, inline_val) = if a.starts_with("--") {
            if let Some(eq) = a.find('=') {
                (&a[..eq], Some(&a[eq + 1..]))
            } else {
                (a.as_str(), None)
            }
        } else {
            (a.as_str(), None)
        };

        let next_val = |idx: &mut usize, inline: Option<&str>, name: &str| -> Result<String, String> {
            if let Some(v) = inline {
                Ok(v.to_string())
            } else if *idx + 1 < args_vec.len() {
                *idx += 1;
                Ok(args_vec[*idx].clone())
            } else {
                Err(format!("Option '{}' requires an argument", name))
            }
        };

        match flag {
            "-h" | "--help" => show_help = true,
            "-v" | "--version" => show_version = true,
            "-q" | "--quiet" => quiet = true,
            "--nogroup" => nogroup = true,
            "--expgroup" => expgroup = true,
            "--extract" => extract = true,
            "--noextract" => extract = false,
            "--casava" => casava = true,
            "--nofilter" => nofilter = true,
            "-o" | "--outdir" => {
                let v = next_val(&mut i, inline_val, flag)?;
                let p = PathBuf::from(&v);
                if !p.exists() || !p.is_dir() {
                    return Err(format!("Specified output directory '{}' does not exist", v));
                }
                outdir = Some(p);
            }
            "-f" | "--format" => {
                let v = next_val(&mut i, inline_val, flag)?;
                format = match v.as_str() {
                    "fastq" => SeqFormat::Fastq,
                    "sam" => SeqFormat::Sam,
                    "bam" => SeqFormat::Bam,
                    "sam_mapped" => SeqFormat::SamMapped,
                    "bam_mapped" => SeqFormat::BamMapped,
                    _ => {
                        return Err(format!(
                            "Unrecognised sequence format '{}', acceptable formats are bam,sam,bam_mapped,sam_mapped and fastq",
                            v
                        ))
                    }
                };
            }
            "-t" | "--threads" => {
                let v = next_val(&mut i, inline_val, flag)?;
                let t: usize = v
                    .parse()
                    .map_err(|_| format!("Invalid thread count '{}'", v))?;
                if t < 1 {
                    return Err("Number of threads must be a positive integer".to_string());
                }
                threads = t;
            }
            "-k" | "--kmers" => {
                let v = next_val(&mut i, inline_val, flag)?;
                let k: usize = v
                    .parse()
                    .map_err(|_| format!("Kmer size '{}' was not a number", v))?;
                if !(2..=10).contains(&k) {
                    return Err("Kmer size must be in the range 2-10".to_string());
                }
                kmer_size = k;
            }
            "-c" | "--contaminants" => {
                let v = next_val(&mut i, inline_val, flag)?;
                let p = PathBuf::from(&v);
                if !p.exists() {
                    return Err(format!(
                        "Contaminant file '{}' did not exist, or could not be read",
                        v
                    ));
                }
                contaminants_file = Some(p);
            }
            "-a" | "--adapters" => {
                let v = next_val(&mut i, inline_val, flag)?;
                let p = PathBuf::from(&v);
                if !p.exists() {
                    return Err(format!(
                        "Adapters file '{}' did not exist, or could not be read",
                        v
                    ));
                }
                adapters_file = Some(p);
            }
            "-l" | "--limits" => {
                let v = next_val(&mut i, inline_val, flag)?;
                let p = PathBuf::from(&v);
                if !p.exists() {
                    return Err(format!(
                        "Limits file '{}' did not exist, or could not be read",
                        v
                    ));
                }
                limits_file = Some(p);
            }
            "-d" | "--dir" | "-j" | "--java" => {
                // Accepted for CLI parity with upstream FastQC
                let _ = next_val(&mut i, inline_val, flag)?;
            }
            _ if a.starts_with('-') => {
                return Err(format!("Unknown option: {}", a));
            }
            _ => {
                inputs.push(a.clone());
            }
        }
        i += 1;
    }

    if nogroup && expgroup {
        return Err("You can't specify both --expgroup and --nogroup in the same run".to_string());
    }

    let (adapters, is_default_adapters) = if let Some(ref p) = adapters_file {
        let txt = fs::read_to_string(p)
            .map_err(|e| format!("Failed to read adapters file '{}': {}", p.display(), e))?;
        let list = parse_tab_list(&txt)
            .into_iter()
            .map(|(name, seq)| AdapterDef { name, seq })
            .collect();
        (list, false)
    } else {
        let list = parse_tab_list(DEFAULT_ADAPTERS_TXT)
            .into_iter()
            .map(|(name, seq)| AdapterDef { name, seq })
            .collect();
        (list, true)
    };

    let contaminants = if let Some(ref p) = contaminants_file {
        let txt = fs::read_to_string(p)
            .map_err(|e| format!("Failed to read contaminants file '{}': {}", p.display(), e))?;
        parse_tab_list(&txt)
            .into_iter()
            .map(|(name, seq)| ContaminantDef { name, seq })
            .collect()
    } else {
        parse_tab_list(DEFAULT_CONTAMINANTS_TXT)
            .into_iter()
            .map(|(name, seq)| ContaminantDef { name, seq })
            .collect()
    };

    let mut limits = Limits::default_limits();
    if let Some(ref p) = limits_file {
        let txt = fs::read_to_string(p)
            .map_err(|e| format!("Failed to read limits file '{}': {}", p.display(), e))?;
        limits.load_str(&txt);
    }

    Ok(Config {
        inputs,
        outdir,
        extract,
        format,
        threads,
        kmer_size,
        quiet,
        nogroup,
        expgroup,
        casava,
        nofilter,
        show_version,
        show_help,
        adapters,
        is_default_adapters,
        contaminants,
        limits,
    })
}

/// Strip known FastQC suffixes from a filename (matching OfflineRunner.java).
pub fn strip_fastqc_suffix(name: &str) -> String {
    let mut s = name.to_string();
    for suffix in &[
        ".gz", ".bz2", ".txt", ".fastq", ".fq", ".csfastq", ".sam", ".bam",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.to_string();
        }
    }
    s
}

/// Compute output base path (`<dir>/<stem>_fastqc`) and display filename.
pub fn output_paths(input: &str, outdir: Option<&Path>) -> (String, PathBuf, String) {
    if input == "stdin" || input == "-" {
        let display_name = "stdin".to_string();
        let stem = "stdin_fastqc".to_string();
        let base_dir = outdir
            .map(|d| d.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."));
        return (display_name, base_dir.join(&stem), stem);
    }
    let path = Path::new(input);
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(input)
        .to_string();
    let stripped = strip_fastqc_suffix(&fname);
    let folder_name = format!("{}_fastqc", stripped);
    let base_dir = if let Some(d) = outdir {
        d.to_path_buf()
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."))
    };
    (fname, base_dir.join(&folder_name), folder_name)
}

pub fn print_help() {
    print!(
        r#"
            FastQC - A high throughput sequence QC analysis tool (fastqc-fast)

SYNOPSIS

	fastqc seqfile1 seqfile2 .. seqfileN

    fastqc [-o output dir] [--(no)extract] [-f fastq|bam|sam]
           [-c contaminant file] seqfile1 .. seqfileN

OPTIONS

    -h --help       Print this help file and exit
    -v --version    Print the version of the program and exit
    -o --outdir     Create all output files in the specified output directory.
                    This directory must exist.
    --casava        Files come from raw casava output. Sequences with the
                    filter flag (:Y:) set in the header will be excluded.
    --nofilter      If running with --casava, do not remove filtered reads.
    --extract       Uncompress the zipped output file after creating it.
    --noextract     Do not uncompress the output file (default).
    --nogroup       Disable grouping of bases for reads >50bp.
    --expgroup      Use exponential base grouping.
    -f --format     Force sequence format: fastq, sam, bam, sam_mapped, bam_mapped.
    -t --threads    Number of worker threads (parallel across files and chunks).
    -c --contaminants  Custom contaminants file (name<tab>sequence).
    -a --adapters   Custom adapters file (name<tab>sequence).
    -l --limits     Custom limits file.
    -k --kmers      Kmer length (2-10, default 7).
    -q --quiet      Suppress progress messages on stdout/stderr.
    -d --dir        Temporary directory (accepted for compatibility).
"#
    );
}
