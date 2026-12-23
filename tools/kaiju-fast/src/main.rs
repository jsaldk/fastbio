// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later

mod classify;
mod fastx;
mod fmi;
mod mkbwt;
mod mkfmi;
mod seg;
mod taxonomy;
mod tools;

use classify::{run_classify, ClassifyConfig, ClassifyKind, SearchMode};
use fmi::{simd_backend_name, KaijuIndex};
use mkbwt::{run_mkbwt, MkbwtArgs};
use mkfmi::{run_mkfmi, MkfmiArgs};
use std::env;
use std::path::Path;
use std::process;
use taxonomy::Taxonomy;
use tools::{
    run_add_taxon_names, run_kaiju_report, run_merge_outputs, AddNamesArgs, ConflictMode,
    MergeArgs, ReportArgs,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn detect_command(argv0: &str, args: &[String]) -> (&'static str, usize) {
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("kaiju");

    let canonical = base
        .strip_suffix("-fast")
        .or_else(|| base.strip_suffix("_fast"))
        .unwrap_or(base);

    match canonical {
        "kaijup" => ("kaijup", 1),
        "kaijux" => ("kaijux", 1),
        "mkbwt" => ("mkbwt", 1),
        "mkfmi" => ("mkfmi", 1),
        "kaijuReport" | "kaijureport" => ("kaijuReport", 1),
        "addTaxonNames" | "addtaxonnames" => ("addTaxonNames", 1),
        "mergeOutputs" | "mergeoutputs" => ("mergeOutputs", 1),
        _ => {
            // Allow `kaiju-fast <subcmd> ...` when invoked via default binary name
            if let Some(sub) = args.get(1) {
                match sub.as_str() {
                    "kaiju" => return ("kaiju", 2),
                    "kaijup" => return ("kaijup", 2),
                    "kaijux" => return ("kaijux", 2),
                    "mkbwt" => return ("mkbwt", 2),
                    "mkfmi" => return ("mkfmi", 2),
                    "kaijuReport" => return ("kaijuReport", 2),
                    "addTaxonNames" => return ("addTaxonNames", 2),
                    "mergeOutputs" => return ("mergeOutputs", 2),
                    _ => {}
                }
            }
            ("kaiju", 1)
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let argv0 = args.first().map(|s| s.as_str()).unwrap_or("kaiju-fast");

    if args.len() == 2 && (args[1] == "--version" || args[1] == "-V") {
        println!("kaiju-fast {} (SIMD: {})", VERSION, simd_backend_name());
        return;
    }

    let (cmd, start_idx) = detect_command(argv0, &args);
    let sub_args = &args[start_idx..];

    let res = match cmd {
        "kaiju" => cli_classify(argv0, ClassifyKind::Kaiju, sub_args),
        "kaijux" => cli_classify(argv0, ClassifyKind::KaijuX, sub_args),
        "kaijup" => cli_classify(argv0, ClassifyKind::KaijuP, sub_args),
        "mkbwt" => cli_mkbwt(sub_args),
        "mkfmi" => cli_mkfmi(sub_args),
        "kaijuReport" => cli_kaiju_report(argv0, sub_args),
        "addTaxonNames" => cli_add_taxon_names(argv0, sub_args),
        "mergeOutputs" => cli_merge_outputs(argv0, sub_args),
        _ => cli_classify(argv0, ClassifyKind::Kaiju, sub_args),
    };

    if let Err(msg) = res {
        if !msg.is_empty() {
            eprintln!("{}", msg);
        }
        process::exit(1);
    }
}

/// Simple POSIX-like getopt helper supporting clustered flags (e.g. `-xv`, `-a greedy`, `-z16`).
struct GetOpt<'a> {
    args: &'a [String],
    idx: usize,
    char_pos: usize,
}

impl<'a> GetOpt<'a> {
    fn new(args: &'a [String]) -> Self {
        Self {
            args,
            idx: 0,
            char_pos: 0,
        }
    }

    fn next(&mut self, spec: &str) -> Result<Option<(char, Option<String>)>, String> {
        while self.idx < self.args.len() {
            let cur = &self.args[self.idx];
            if self.char_pos == 0 {
                if !cur.starts_with('-') || cur == "-" {
                    return Ok(None);
                }
                if cur == "--" {
                    self.idx += 1;
                    return Ok(None);
                }
                self.char_pos = 1;
            }
            let bytes = cur.as_bytes();
            let ch = bytes[self.char_pos] as char;
            self.char_pos += 1;

            let Some(pos) = spec.find(ch) else {
                return Err(format!("Unknown option -{}", ch));
            };
            let takes_arg = spec.as_bytes().get(pos + 1) == Some(&b':');
            if takes_arg {
                let val = if self.char_pos < bytes.len() {
                    let s = cur[self.char_pos..].to_string();
                    self.idx += 1;
                    self.char_pos = 0;
                    s
                } else {
                    self.idx += 1;
                    self.char_pos = 0;
                    if self.idx >= self.args.len() {
                        return Err(format!("Option -{} requires an argument", ch));
                    }
                    let s = self.args[self.idx].clone();
                    self.idx += 1;
                    s
                };
                return Ok(Some((ch, Some(val))));
            } else {
                if self.char_pos >= bytes.len() {
                    self.idx += 1;
                    self.char_pos = 0;
                }
                return Ok(Some((ch, None)));
            }
        }
        Ok(None)
    }
}

fn usage_kaiju(prog: &str, kind: ClassifyKind) {
    match kind {
        ClassifyKind::Kaiju => {
            eprintln!("Usage:\n   {} -t nodes.dmp -f kaiju_db.fmi -i reads.fastq [-j reads2.fastq]\n", prog);
            eprintln!("Mandatory arguments:");
            eprintln!("   -t FILENAME   Name of nodes.dmp file");
            eprintln!("   -f FILENAME   Name of database (.fmi) file");
            eprintln!("   -i FILENAME   Name of input file containing reads in FASTA or FASTQ format (.gz supported)\n");
            eprintln!("Optional arguments:");
            eprintln!("   -j FILENAME   Name of second input file for paired-end reads");
            eprintln!("   -o FILENAME   Name of output file. If not specified, output will be printed to STDOUT");
            eprintln!("   -z INT        Number of parallel threads (default: 1)");
            eprintln!("   -a STRING     Run mode, either \"mem\" or \"greedy\" (default: mem)");
            eprintln!("   -e INT        Number of mismatches allowed in Greedy mode (default: 0)");
            eprintln!("   -m INT        Minimum match length (default: 11)");
            eprintln!("   -s INT        Minimum match score in Greedy mode (default: 65)");
            eprintln!("   -x            Enable SEG low complexity filter");
            eprintln!("   -p            Input sequences are protein sequences");
            eprintln!("   -v            Enable verbose output");
        }
        ClassifyKind::KaijuX => {
            eprintln!("Usage:\n   {} -f proteins.fmi -i reads.fastq [-j reads2.fastq]\n", prog);
            eprintln!("Mandatory arguments:");
            eprintln!("   -f FILENAME   Name of database (.fmi) file");
            eprintln!("   -i FILENAME   Name of input file containing reads in FASTA or FASTQ format (.gz supported)\n");
            eprintln!("Optional arguments:");
            eprintln!("   -j FILENAME   Name of second input file for paired-end reads");
            eprintln!("   -o FILENAME   Name of output file. If not specified, output will be printed to STDOUT");
            eprintln!("   -z INT        Number of parallel threads (default: 1)");
            eprintln!("   -a STRING     Run mode, either \"mem\" or \"greedy\" (default: mem)");
            eprintln!("   -e INT        Number of mismatches allowed in Greedy mode (default: 0)");
            eprintln!("   -m INT        Minimum match length (default: 11)");
            eprintln!("   -s INT        Minimum match score in Greedy mode (default: 65)");
            eprintln!("   -x            Enable SEG low complexity filter");
            eprintln!("   -v            Enable verbose output.");
        }
        ClassifyKind::KaijuP => {
            eprintln!("Usage:\n   {} -f proteins.fmi -i reads.faa\n", prog);
            eprintln!("Mandatory arguments:");
            eprintln!("   -f FILENAME   Name of database (.fmi) file");
            eprintln!("   -i FILENAME   Name of input file containing reads in FASTA or FASTQ format (.gz supported)\n");
            eprintln!("Optional arguments:");
            eprintln!("   -o FILENAME   Name of output file. If not specified, output will be printed to STDOUT");
            eprintln!("   -z INT        Number of parallel threads (default: 1)");
            eprintln!("   -a STRING     Run mode, either \"mem\" or \"greedy\" (default: mem)");
            eprintln!("   -e INT        Number of mismatches allowed in Greedy mode (default: 0)");
            eprintln!("   -m INT        Minimum match length (default: 11)");
            eprintln!("   -s INT        Minimum match score in Greedy mode (default: 65)");
            eprintln!("   -x            Enable SEG low complexity filter");
            eprintln!("   -v            Enable verbose output.");
        }
    }
}

fn cli_classify(prog: &str, kind: ClassifyKind, args: &[String]) -> Result<(), String> {
    let mut nodes_filename = String::new();
    let mut fmi_filename = String::new();
    let mut in1_filename = String::new();
    let mut in2_filename = String::new();
    let mut out_filename = String::new();

    let mut mode = SearchMode::Mem;
    let mut min_score: i32 = 65;
    let mut min_fragment_length: i32 = 11;
    let mut seed_length: i32 = 7;
    let mut mismatches: i32 = 0;
    let mut num_threads: i32 = 1;
    let mut verbose = false;
    let mut _debug = false;
    let mut input_is_protein = kind == ClassifyKind::KaijuP;
    let mut seg = false;

    let spec = match kind {
        ClassifyKind::Kaiju => "a:hdpxvn:m:e:l:t:f:i:j:s:z:o:",
        ClassifyKind::KaijuX => "a:hdxvn:m:e:l:f:i:j:s:z:o:",
        ClassifyKind::KaijuP => "a:hdxvn:m:e:l:f:i:s:z:o:",
    };

    let mut go = GetOpt::new(args);
    while let Some((opt, val)) = go.next(spec)? {
        match opt {
            'a' => {
                let v = val.unwrap();
                match v.as_str() {
                    "mem" => mode = SearchMode::Mem,
                    "greedy" | "greedyblosum" => mode = SearchMode::GreedyBlosum,
                    _ => {
                        eprintln!("-a must be a valid mode.");
                        usage_kaiju(prog, kind);
                        return Err(String::new());
                    }
                }
            }
            'h' => {
                usage_kaiju(prog, kind);
                return Err(String::new());
            }
            'd' => _debug = true,
            'v' => verbose = true,
            'p' => input_is_protein = true,
            'x' => seg = true,
            'o' => out_filename = val.unwrap(),
            'f' => fmi_filename = val.unwrap(),
            't' => nodes_filename = val.unwrap(),
            'i' => in1_filename = val.unwrap(),
            'j' => in2_filename = val.unwrap(),
            'l' => {
                if let Ok(v) = val.as_deref().unwrap().parse::<i32>() {
                    seed_length = v;
                } else {
                    eprintln!("Invalid argument in -l {}", val.unwrap());
                }
            }
            's' => {
                if let Ok(v) = val.as_deref().unwrap().parse::<i32>() {
                    min_score = v;
                } else {
                    eprintln!("Invalid argument in -s {}", val.unwrap());
                }
            }
            'm' => {
                if let Ok(v) = val.as_deref().unwrap().parse::<i32>() {
                    min_fragment_length = v;
                } else {
                    eprintln!("Invalid argument in -m {}", val.unwrap());
                }
            }
            'e' => {
                if let Ok(v) = val.as_deref().unwrap().parse::<i32>() {
                    mismatches = v;
                } else {
                    eprintln!("Invalid numerical argument in -e {}", val.unwrap());
                }
            }
            'z' => {
                if let Ok(v) = val.as_deref().unwrap().parse::<i32>() {
                    num_threads = v;
                } else {
                    eprintln!("Invalid argument in -z {}", val.unwrap());
                }
            }
            'n' => {}
            _ => {
                usage_kaiju(prog, kind);
                return Err(String::new());
            }
        }
    }

    if min_score <= 0 {
        eprintln!("Error: Min Score (-s) must be greater than 0.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }
    if num_threads <= 0 {
        eprintln!("Error: Number of threads (-z) must be greater than 0.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }
    if min_fragment_length <= 0 {
        eprintln!("Error: Min fragment length (-m) must be greater than 0.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }
    if mismatches < 0 {
        eprintln!("Error: Number of mismatches must be >= 0.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }
    if seed_length < 7 {
        eprintln!("Error: Seed length must be >= 7.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }
    if kind == ClassifyKind::Kaiju && nodes_filename.is_empty() {
        eprintln!("Error: Please specify the location of the nodes.dmp file, using the -t option.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }
    if fmi_filename.is_empty() {
        eprintln!("Error: Please specify the location of the FMI file, using the -f option.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }
    if in1_filename.is_empty() {
        eprintln!("Error: Please specify the location of the input file, using the -i option.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }
    if !in2_filename.is_empty() && input_is_protein {
        eprintln!("Error: Protein input only supports one input file.");
        usage_kaiju(prog, kind);
        return Err(String::new());
    }

    let (taxonomy, index) = if kind == ClassifyKind::Kaiju && num_threads > 1 {
        if verbose {
            eprintln!(" Reading taxonomic tree from file {}", nodes_filename);
            eprintln!(
                " Reading index from file {} (SIMD: {})",
                fmi_filename,
                simd_backend_name()
            );
        }
        let tax_threads = (num_threads as usize / 2).clamp(2, 8);
        let idx_threads = (num_threads as usize).clamp(2, 16);
        let nodes_p = Path::new(&nodes_filename);
        let fmi_p = Path::new(&fmi_filename);
        let (tax_res, idx_res) = std::thread::scope(|s| {
            let h_tax = s.spawn(|| Taxonomy::load_nodes_with_threads(nodes_p, tax_threads));
            let idx_res = KaijuIndex::load(fmi_p, true, idx_threads);
            let tax_res = h_tax.join().unwrap_or_else(|_| Err("Taxonomy load thread panicked".to_string()));
            (tax_res, idx_res)
        });
        (Some(tax_res?), idx_res?)
    } else {
        let taxonomy = if kind == ClassifyKind::Kaiju {
            if verbose {
                eprintln!(" Reading taxonomic tree from file {}", nodes_filename);
            }
            Some(Taxonomy::load_nodes_with_threads(
                Path::new(&nodes_filename),
                num_threads as usize,
            )?)
        } else {
            None
        };

        if verbose {
            eprintln!(
                " Reading index from file {} (SIMD: {})",
                fmi_filename,
                simd_backend_name()
            );
        }
        let index = KaijuIndex::load(
            Path::new(&fmi_filename),
            kind == ClassifyKind::Kaiju,
            num_threads as usize,
        )?;
        (taxonomy, index)
    };

    let cfg = ClassifyConfig {
        kind,
        mode,
        min_score: min_score as u32,
        min_fragment_length: min_fragment_length as usize,
        seed_length: seed_length as usize,
        mismatches: mismatches as u32,
        seg,
        input_is_protein,
        verbose,
        num_threads: num_threads as usize,
    };

    let in2_opt = if in2_filename.is_empty() {
        None
    } else {
        Some(Path::new(&in2_filename))
    };
    let out_opt = if out_filename.is_empty() {
        None
    } else {
        Some(Path::new(&out_filename))
    };

    run_classify(
        Path::new(&in1_filename),
        in2_opt,
        out_opt,
        &index,
        taxonomy.as_ref(),
        &cfg,
    )
}

fn cli_mkbwt(args: &[String]) -> Result<(), String> {
    let mut in_filename: Option<String> = None;
    let mut out_filename: Option<String> = None;
    let mut alphabet_spec = "protein".to_string();
    let mut n_threads: usize = 2;
    let mut checkpoint: u32 = 5;
    let mut case_sens = false;
    let mut rev_comp = false;
    let mut term = b'*';
    let mut rev_sort = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "-help" | "--help" => {
                eprintln!("Usage: mkbwt [-o outprefix] [-a Alphabet] [-n threads] [-e checkpoint] [-c] [-r] [-t term] [-s] [input.faa]");
                return Ok(());
            }
            "-o" | "-outfilename" => {
                i += 1;
                out_filename = Some(args.get(i).ok_or("mkbwt: missing value for -o")?.clone());
            }
            "-a" | "-Alphabet" => {
                i += 1;
                alphabet_spec = args.get(i).ok_or("mkbwt: missing value for -a")?.clone();
            }
            "-n" | "-nThreads" => {
                i += 1;
                n_threads = args
                    .get(i)
                    .ok_or("mkbwt: missing value for -n")?
                    .parse::<usize>()
                    .map_err(|_| "mkbwt: invalid -n")?
                    .max(1);
            }
            "-l" | "-length" => {
                i += 1;
                let _ = args.get(i).ok_or("mkbwt: missing value for -l")?;
            }
            "-e" | "-checkpoint" => {
                i += 1;
                checkpoint = args
                    .get(i)
                    .ok_or("mkbwt: missing value for -e")?
                    .parse::<u32>()
                    .map_err(|_| "mkbwt: invalid -e")?;
            }
            "-c" | "-caseSens" => case_sens = true,
            "-nocaseSens" => case_sens = false,
            "-r" | "-revComp" => rev_comp = true,
            "-norevComp" => rev_comp = false,
            "-s" | "-revsort" => rev_sort = true,
            "-norevsort" => rev_sort = false,
            "-t" | "-term" => {
                i += 1;
                let tv = args.get(i).ok_or("mkbwt: missing value for -t")?;
                term = tv.as_bytes().first().copied().unwrap_or(b'*');
            }
            other if other.starts_with('-') => {
                return Err(format!("mkbwt: unknown option {}", other));
            }
            pos_arg => {
                if in_filename.is_none() {
                    in_filename = Some(pos_arg.to_string());
                } else {
                    return Err(format!("mkbwt: unexpected extra argument {}", pos_arg));
                }
            }
        }
        i += 1;
    }

    let out = match (out_filename, &in_filename) {
        (Some(o), _) => o,
        (None, Some(inp)) => inp.clone(),
        (None, None) => {
            return Err(
                "mkbwt: You need to specify name for output file if sequences are read on stdin"
                    .to_string(),
            );
        }
    };

    run_mkbwt(&MkbwtArgs {
        in_filename,
        out_filename: out,
        alphabet_spec,
        n_threads,
        checkpoint,
        case_sens,
        rev_comp,
        term,
        rev_sort,
    })
}

fn cli_mkfmi(args: &[String]) -> Result<(), String> {
    let mut prefix: Option<String> = None;
    let mut remove_cmd: Option<String> = None;
    let mut n_threads: usize = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "-help" | "--help" => {
                eprintln!("Usage: mkfmi [-r removecmd] [-n threads] <prefix>");
                return Ok(());
            }
            "-r" | "-removecmd" => {
                i += 1;
                remove_cmd = Some(args.get(i).ok_or("mkfmi: missing value for -r")?.clone());
            }
            "-n" | "-nThreads" => {
                i += 1;
                n_threads = args
                    .get(i)
                    .ok_or("mkfmi: missing value for -n")?
                    .parse::<usize>()
                    .map_err(|_| "mkfmi: invalid -n")?
                    .max(1);
            }
            other if other.starts_with('-') => {
                return Err(format!("mkfmi: unknown option {}", other));
            }
            pos => {
                if prefix.is_none() {
                    prefix = Some(pos.to_string());
                } else {
                    return Err(format!("mkfmi: unexpected extra argument {}", pos));
                }
            }
        }
        i += 1;
    }

    let Some(pref) = prefix else {
        return Err("You have to specify name for index files (first argument)".to_string());
    };
    run_mkfmi(&MkfmiArgs {
        prefix: pref,
        remove_cmd,
        n_threads,
    })
}

fn cli_kaiju_report(prog: &str, args: &[String]) -> Result<(), String> {
    let mut nodes_filename = String::new();
    let mut names_filename = String::new();
    let mut in_filename = String::new();
    let mut out_filename = String::new();
    let mut rank = String::new();
    let mut min_percent: f32 = 0.0;
    let mut min_read_count: i32 = 0;
    let mut filter_unclassified = false;
    let mut _verbose = false;

    let mut go = GetOpt::new(args);
    while let Some((opt, val)) = go.next("hvur:n:t:i:o:m:c:")? {
        match opt {
            'h' => {
                eprintln!("Usage: {} -t nodes.dmp -n names.dmp -i kaiju.out -o kaiju.report -r rank", prog);
                return Err(String::new());
            }
            'v' => _verbose = true,
            'u' => filter_unclassified = true,
            'r' => rank = val.unwrap(),
            'o' => out_filename = val.unwrap(),
            'n' => names_filename = val.unwrap(),
            't' => nodes_filename = val.unwrap(),
            'i' => in_filename = val.unwrap(),
            'c' => {
                if let Ok(v) = val.as_deref().unwrap().parse::<i32>() {
                    min_read_count = v;
                }
            }
            'm' => {
                if let Ok(v) = val.as_deref().unwrap().parse::<f32>() {
                    min_percent = v;
                }
            }
            _ => return Err("Invalid option".to_string()),
        }
    }

    if names_filename.is_empty()
        || nodes_filename.is_empty()
        || out_filename.is_empty()
        || in_filename.is_empty()
        || rank.is_empty()
    {
        return Err("Error: -t, -n, -i, -o, and -r are mandatory for kaijuReport.".to_string());
    }
    if !matches!(
        rank.as_str(),
        "phylum" | "class" | "order" | "family" | "genus" | "species"
    ) {
        return Err(
            "Error: Rank must be one of: phylum, class, order, family, genus, species.".to_string(),
        );
    }
    if min_read_count < 0 || !(0.0..=100.0).contains(&min_percent) {
        return Err("Error: Invalid -c or -m threshold.".to_string());
    }
    if min_percent > 0.0 && min_read_count > 0 {
        return Err(
            "Error: Either specify minimum percent with -m or minimum read count with -c."
                .to_string(),
        );
    }

    run_kaiju_report(&ReportArgs {
        nodes_filename,
        names_filename,
        in_filename,
        out_filename,
        rank,
        min_percent,
        min_read_count,
        filter_unclassified,
    })
}

fn cli_add_taxon_names(prog: &str, args: &[String]) -> Result<(), String> {
    let mut nodes_filename = String::new();
    let mut names_filename = String::new();
    let mut in_filename = String::new();
    let mut out_filename: Option<String> = None;
    let mut filter_unclassified = false;
    let mut full_path = false;
    let mut ranks: Option<String> = None;
    let mut _verbose = false;

    let mut go = GetOpt::new(args);
    while let Some((opt, val)) = go.next("hvpur:n:t:i:o:")? {
        match opt {
            'h' => {
                eprintln!("Usage: {} -t nodes.dmp -n names.dmp -i kaiju.out [-o kaiju-names.out]", prog);
                return Err(String::new());
            }
            'v' => _verbose = true,
            'u' => filter_unclassified = true,
            'p' => full_path = true,
            'o' => out_filename = val,
            'n' => names_filename = val.unwrap(),
            't' => nodes_filename = val.unwrap(),
            'i' => in_filename = val.unwrap(),
            'r' => ranks = val,
            _ => return Err("Invalid option".to_string()),
        }
    }

    if names_filename.is_empty() || nodes_filename.is_empty() || in_filename.is_empty() {
        return Err("Error: -t, -n, and -i are mandatory for addTaxonNames.".to_string());
    }
    if ranks.is_some() && full_path {
        return Err("Error: Please use either option -r or -p, but not both of them.".to_string());
    }

    run_add_taxon_names(&AddNamesArgs {
        nodes_filename,
        names_filename,
        in_filename,
        out_filename,
        filter_unclassified,
        full_path,
        ranks,
    })
}

fn cli_merge_outputs(prog: &str, args: &[String]) -> Result<(), String> {
    let mut nodes_filename: Option<String> = None;
    let mut in1_filename = String::new();
    let mut in2_filename = String::new();
    let mut out_filename: Option<String> = None;
    let mut conflict = ConflictMode::First;
    let mut verbose = false;
    let mut _debug = false;

    let mut go = GetOpt::new(args);
    while let Some((opt, val)) = go.next("hdvc:n:t:i:j:o:")? {
        match opt {
            'h' => {
                eprintln!("Usage: {} -i in1.tsv -j in2.tsv [-o out.tsv] [-c 1|2|lca] [-t nodes.dmp]", prog);
                return Err(String::new());
            }
            'v' => verbose = true,
            'd' => _debug = true,
            'c' => match val.as_deref().unwrap() {
                "1" => conflict = ConflictMode::First,
                "2" => conflict = ConflictMode::Second,
                "lca" => conflict = ConflictMode::Lca,
                _ => {
                    return Err(
                        "Error: Value of argument -c must be either 1, 2, or lca.".to_string()
                    );
                }
            },
            'o' => out_filename = val,
            't' => nodes_filename = val,
            'i' => in1_filename = val.unwrap(),
            'j' => in2_filename = val.unwrap(),
            'n' => {}
            _ => return Err("Invalid option".to_string()),
        }
    }

    if conflict == ConflictMode::Lca && nodes_filename.is_none() {
        return Err(
            "Error: LCA mode requires the name of the nodes.dmp file, using the -t option."
                .to_string(),
        );
    }
    if in1_filename.is_empty() || in2_filename.is_empty() {
        return Err("Error: -i and -j are mandatory for mergeOutputs.".to_string());
    }

    run_merge_outputs(&MergeArgs {
        in1_filename,
        in2_filename,
        out_filename,
        nodes_filename,
        conflict,
        verbose,
    })
}
