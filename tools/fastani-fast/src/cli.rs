use std::fs::File;
use std::io::{BufRead, BufReader};

#[derive(Debug, Clone)]
pub struct Config {
    pub query_files: Vec<String>,
    pub ref_files: Vec<String>,
    pub output_file: String,
    pub kmer_size: u32,
    pub threads: usize,
    pub frag_len: u32,
    pub min_fraction: f64,
    #[allow(dead_code)]
    pub max_ratio_diff: f64,
    pub visualize: bool,
    pub matrix: bool,
    #[allow(dead_code)]
    pub sanity_check: bool,
}

pub enum CliAction {
    Run(Config),
    Help,
    Version,
}

pub fn help_text(prog: &str) -> String {
    format!(
        "\
-----------------
fastANI is a fast alignment-free implementation for computing whole-genome Average Nucleotide Identity (ANI) between genomes
-----------------
Example usage:
$ fastANI -q genome1.fa -r genome2.fa -o output.txt
$ fastANI -q genome1.fa --rl genome_list.txt -o output.txt

SYNOPSIS
--------
{prog} [-h] [-r <value>] [--rl <value>] [-q <value>] [--ql <value>]
    [-k <value>] [-t <value>] [--fragLen <value>] [--minFraction <value>]
    [--maxRatioDiff <value>] [--visualize] [--matrix] [-o <value>] [-s] [-v]

OPTIONS
--------
-h, --help
     print this help page

-r, --ref <value>
     reference genome (fasta/fastq)[.gz]

--rl, --refList <value>
     a file containing list of reference genome files, one genome per line

-q, --query <value>
     query genome (fasta/fastq)[.gz]

--ql, --queryList <value>
     a file containing list of query genome files, one genome per line

-k, --kmer <value>
     kmer size <= 16 [default : 16]

-t, --threads <value>
     thread count for parallel execution [default : 1]

--fragLen <value>
     fragment length [default : 3,000]

--minFraction <value>
     minimum fraction of genome that must be shared for trusting ANI. If
     reference and query genome size differ, smaller one among the two is
     considered. [default : 0.2]

--maxRatioDiff <value>
     maximum difference between (Total Ref. Length/Total Occ. Hashes) and (Total
     Ref. Length/Total No. Hashes). [default : 10.0]

--visualize
     output mappings for visualization, can be enabled for single genome to
     single genome comparison only [disabled by default]

--matrix
     also output ANI values as lower triangular matrix (format inspired from
     phylip). If enabled, you should expect an output file with .matrix
     extension [disabled by default]

-o, --output <value>
     output file name

-s, --sanityCheck
     run sanity check

-v, --version
     show version
"
    )
}

fn read_file_list(path: &str) -> Result<Vec<String>, String> {
    let f = File::open(path).map_err(|e| format!("Failed to open list file '{}': {}", path, e))?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| {
            format!(
                "Failed to read line {} of list file '{}': {}",
                idx + 1,
                path,
                e
            )
        })?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    if out.is_empty() {
        return Err(format!("List file '{}' contains no genome paths", path));
    }
    Ok(out)
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    if args.len() <= 1 {
        return Ok(CliAction::Help);
    }

    let mut query: Option<String> = None;
    let mut query_list: Option<String> = None;
    let mut reference: Option<String> = None;
    let mut ref_list: Option<String> = None;
    let mut output_file: Option<String> = None;
    let mut kmer_size: u32 = 16;
    let mut threads: usize = 1;
    let mut frag_len: u32 = 3000;
    let mut min_fraction: f64 = 0.2;
    let mut max_ratio_diff: f64 = 10.0;
    let mut visualize = false;
    let mut matrix = false;
    let mut sanity_check = false;

    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline_val) = if let Some(eq) = arg.find('=') {
            (&arg[..eq], Some(&arg[eq + 1..]))
        } else {
            (arg, None)
        };

        let mut next_val = |flag_name: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                Ok(v.to_string())
            } else {
                i += 1;
                if i >= args.len() {
                    return Err(format!("Missing value for option {}", flag_name));
                }
                Ok(args[i].clone())
            }
        };

        match flag {
            "-h" | "--help" => return Ok(CliAction::Help),
            "-v" | "--version" => return Ok(CliAction::Version),
            "-q" | "--query" => query = Some(next_val(flag)?),
            "--ql" | "--queryList" => query_list = Some(next_val(flag)?),
            "-r" | "--ref" => reference = Some(next_val(flag)?),
            "--rl" | "--refList" => ref_list = Some(next_val(flag)?),
            "-o" | "--output" => output_file = Some(next_val(flag)?),
            "-k" | "--kmer" => {
                let s = next_val(flag)?;
                kmer_size = s
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid kmer size '{}'", s))?;
            }
            "-t" | "--threads" => {
                let s = next_val(flag)?;
                threads = s
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid thread count '{}'", s))?;
            }
            "--fragLen" => {
                let s = next_val(flag)?;
                frag_len = s
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid fragment length '{}'", s))?;
            }
            "--minFraction" => {
                let s = next_val(flag)?;
                min_fraction = s
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid minFraction '{}'", s))?;
            }
            "--maxRatioDiff" => {
                let s = next_val(flag)?;
                max_ratio_diff = s
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid maxRatioDiff '{}'", s))?;
            }
            "--visualize" => visualize = true,
            "--matrix" => matrix = true,
            "-s" | "--sanityCheck" => sanity_check = true,
            other => return Err(format!("Unknown argument: {}", other)),
        }
        i += 1;
    }

    if query.is_some() && query_list.is_some() {
        return Err("Specify either -q/--query or --ql/--queryList, not both".to_string());
    }
    if reference.is_some() && ref_list.is_some() {
        return Err("Specify either -r/--ref or --rl/--refList, not both".to_string());
    }

    let query_files = if let Some(q) = query {
        vec![q]
    } else if let Some(ql) = query_list {
        read_file_list(&ql)?
    } else {
        return Err("Query genome (-q or --ql) is required".to_string());
    };

    let ref_files = if let Some(r) = reference {
        vec![r]
    } else if let Some(rl) = ref_list {
        read_file_list(&rl)?
    } else {
        return Err("Reference genome (-r or --rl) is required".to_string());
    };

    let output_file = output_file.ok_or_else(|| "Output file (-o/--output) is required".to_string())?;

    if kmer_size == 0 || kmer_size > 16 {
        return Err(format!("kmer size must be in 1..=16, got {}", kmer_size));
    }
    if threads == 0 {
        return Err("Thread count must be >= 1".to_string());
    }
    if frag_len < kmer_size {
        return Err(format!(
            "Fragment length ({}) must be >= kmer size ({})",
            frag_len, kmer_size
        ));
    }
    if !(0.0..=1.0).contains(&min_fraction) || min_fraction.is_nan() {
        return Err(format!(
            "minFraction must be in [0.0, 1.0], got {}",
            min_fraction
        ));
    }
    if max_ratio_diff < 0.0 || max_ratio_diff.is_nan() {
        return Err(format!(
            "maxRatioDiff must be >= 0.0, got {}",
            max_ratio_diff
        ));
    }
    if visualize && (query_files.len() != 1 || ref_files.len() != 1) {
        return Err(
            "--visualize can be enabled for single genome to single genome comparison only"
                .to_string(),
        );
    }

    Ok(CliAction::Run(Config {
        query_files,
        ref_files,
        output_file,
        kmer_size,
        threads,
        frag_len,
        min_fraction,
        max_ratio_diff,
        visualize,
        matrix,
        sanity_check,
    }))
}
