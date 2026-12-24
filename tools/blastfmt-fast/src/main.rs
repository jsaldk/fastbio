use blastfmt_fast::blast_formatter::{self, FormatOpts};
use blastfmt_fast::convert2blastmask::{self, ConvertOpts, MaskAlgo, MaskInFmt, MaskOutFmt};
use blastfmt_fast::simd::SimdMode;
use std::env;
use std::path::Path;
use std::process;

const VERSION_C2B: &str = "convert2blastmask: 1.0.0\n Package: blast 2.9.0+ (blastfmt-fast 0.2.0)\n";
const VERSION_BF: &str = "blast_formatter: 2.9.0+\n Package: blast 2.9.0+ (blastfmt-fast 0.2.0)\n";

const HELP_C2B: &str = "USAGE
  convert2blastmask [-h] [-help] [-in input_file_name] [-out output_file_name]
    [-outfmt output_format] [-infmt input_format] [-in_format input_format] [-parse_seqids]
    -masking_algorithm mask_program_name -masking_options mask_program_options
    [-version] [--device cpu|gpu|auto] [--gpu N] [--simd auto|avx512|avx2|scalar]
    [-t|--threads N]

DESCRIPTION
   Convert masking information in lower-case masked FASTA or interval input to file
   formats suitable for makeblastdb (clean-room blastfmt-fast 0.2.0)
";

const HELP_BF: &str = "USAGE
  blast_formatter [-h] [-help] [-rid BLAST_RID] [-archive ArchiveFile]
    [-outfmt format] [-show_gis] [-num_descriptions int_value]
    [-num_alignments int_value] [-line_length line_length]
    [-sorthits sort_hits] [-sorthsps sort_hsps]
    [-max_target_seqs num_sequences] [-out output_file] [-parse_deflines]
    [-version] [--device cpu|gpu|auto] [--gpu N] [--simd auto|avx512|avx2|scalar]
    [-t|--threads N]

DESCRIPTION
   Stand-alone BLAST formatter client, version 2.9.0+ (clean-room blastfmt-fast 0.2.0)
";

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Program {
    Convert2BlastMask,
    BlastFormatter,
}

fn next_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for argument {flag}"))
}

fn run_convert(args: &[String]) -> Result<(), String> {
    let mut input = "-".to_string();
    let mut output = "-".to_string();
    let mut in_format: Option<MaskInFmt> = None;
    let mut outfmt = MaskOutFmt::Asn1Text;
    let mut algo: Option<MaskAlgo> = None;
    let mut options: Option<String> = None;
    let mut parse_seqids = false;
    let mut threads = default_threads();
    let mut simd = SimdMode::Auto;
    let mut use_gpu = false;
    let mut auto_gpu = false;
    let mut gpu_id = 0i32;
    let mut cuda_lib: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "-help" | "--help" => {
                print!("{HELP_C2B}");
                return Ok(());
            }
            "-version" | "--version" => {
                print!("{VERSION_C2B}");
                return Ok(());
            }
            "-in" => input = next_val(args, &mut i, "-in")?,
            "-out" => output = next_val(args, &mut i, "-out")?,
            "-in_format" | "-infmt" => {
                let flag = args[i].clone();
                let v = next_val(args, &mut i, &flag)?;
                in_format = Some(MaskInFmt::parse(&v)?);
            }
            "-outfmt" => {
                let v = next_val(args, &mut i, "-outfmt")?;
                outfmt = MaskOutFmt::parse(&v)?;
            }
            "-masking_algorithm" => {
                let v = next_val(args, &mut i, "-masking_algorithm")?;
                algo = Some(MaskAlgo::parse(&v)?);
            }
            "-masking_options" => {
                options = Some(next_val(args, &mut i, "-masking_options")?);
            }
            "-parse_seqids" => parse_seqids = true,
            "-t" | "--threads" => {
                let v = next_val(args, &mut i, "-t/--threads")?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{v}'"))?;
                if threads == 0 {
                    return Err("thread count must be >= 1".to_string());
                }
            }
            "--simd" => {
                let v = next_val(args, &mut i, "--simd")?;
                simd = SimdMode::parse(&v)?;
            }
            "--device" => {
                let v = next_val(args, &mut i, "--device")?;
                match v.to_ascii_lowercase().as_str() {
                    "cpu" => {
                        use_gpu = false;
                        auto_gpu = false;
                    }
                    "gpu" | "cuda" => {
                        use_gpu = true;
                        auto_gpu = false;
                    }
                    "auto" => {
                        use_gpu = false;
                        auto_gpu = true;
                    }
                    other => {
                        return Err(format!(
                            "invalid --device '{other}' (expected cpu|gpu|auto)"
                        ))
                    }
                }
            }
            "--gpu" => {
                let v = next_val(args, &mut i, "--gpu")?;
                gpu_id = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --gpu index '{v}'"))?;
            }
            "--cuda-lib" => {
                cuda_lib = Some(next_val(args, &mut i, "--cuda-lib")?);
            }
            other => {
                return Err(format!("unknown argument for convert2blastmask: '{other}'"));
            }
        }
        i += 1;
    }

    let algo = algo.ok_or_else(|| {
        "missing mandatory argument '-masking_algorithm' (use -help for usage)".to_string()
    })?;
    let options = options.ok_or_else(|| {
        "missing mandatory argument '-masking_options' (use -help for usage)".to_string()
    })?;

    convert2blastmask::run(&ConvertOpts {
        input,
        output,
        in_format,
        outfmt,
        algo,
        options,
        parse_seqids,
        threads,
        simd,
        use_gpu,
        auto_gpu,
        gpu_id,
        cuda_lib,
    })
}

fn run_formatter(args: &[String]) -> Result<(), String> {
    let mut archive: Option<String> = None;
    let mut rid: Option<String> = None;
    let mut output = "-".to_string();
    let mut outfmt = "0".to_string();
    let mut show_gis = false;
    let mut num_descriptions = 500usize;
    let mut num_alignments = 250usize;
    let mut max_target_seqs: Option<usize> = None;
    let mut line_length = 60usize;
    let mut sort_hits = 0usize;
    let mut sort_hsps = 0usize;
    let mut threads = default_threads();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "-help" | "--help" => {
                print!("{HELP_BF}");
                return Ok(());
            }
            "-version" | "--version" => {
                print!("{VERSION_BF}");
                return Ok(());
            }
            "-archive" => archive = Some(next_val(args, &mut i, "-archive")?),
            "-rid" => rid = Some(next_val(args, &mut i, "-rid")?),
            "-out" => output = next_val(args, &mut i, "-out")?,
            "-outfmt" => outfmt = next_val(args, &mut i, "-outfmt")?,
            "-show_gis" => show_gis = true,
            "-parse_deflines" | "-html" => {}
            "-num_descriptions" => {
                let v = next_val(args, &mut i, "-num_descriptions")?;
                num_descriptions = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -num_descriptions '{v}'"))?;
            }
            "-num_alignments" => {
                let v = next_val(args, &mut i, "-num_alignments")?;
                num_alignments = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -num_alignments '{v}'"))?;
            }
            "-max_target_seqs" => {
                let v = next_val(args, &mut i, "-max_target_seqs")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -max_target_seqs '{v}'"))?;
                if n == 0 {
                    return Err("-max_target_seqs must be >= 1".to_string());
                }
                max_target_seqs = Some(n);
            }
            "-line_length" => {
                let v = next_val(args, &mut i, "-line_length")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -line_length '{v}'"))?;
                if n == 0 {
                    return Err("-line_length must be >= 1".to_string());
                }
                line_length = n;
            }
            "-sorthits" => {
                let v = next_val(args, &mut i, "-sorthits")?;
                sort_hits = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -sorthits '{v}'"))?;
            }
            "-sorthsps" => {
                let v = next_val(args, &mut i, "-sorthsps")?;
                sort_hsps = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -sorthsps '{v}'"))?;
            }
            "-t" | "--threads" => {
                let v = next_val(args, &mut i, "-t/--threads")?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{v}'"))?;
                if threads == 0 {
                    return Err("thread count must be >= 1".to_string());
                }
            }
            "--device" => {
                let v = next_val(args, &mut i, "--device")?;
                if !matches!(
                    v.to_ascii_lowercase().as_str(),
                    "cpu" | "gpu" | "cuda" | "auto"
                ) {
                    return Err(format!("invalid --device '{v}' (expected cpu|gpu|auto)"));
                }
            }
            "--gpu" | "--cuda-lib" => {
                let flag = args[i].clone();
                let _ = next_val(args, &mut i, &flag)?;
            }
            "--simd" => {
                let v = next_val(args, &mut i, "--simd")?;
                let _ = SimdMode::parse(&v)?;
            }
            other => {
                return Err(format!("unknown argument for blast_formatter: '{other}'"));
            }
        }
        i += 1;
    }

    if rid.is_some() {
        return Err(
            "-rid requires remote NCBI BLAST servers, which are disabled in local-only blastfmt-fast. Use -archive <asn1_text_file> instead."
                .to_string(),
        );
    }

    let archive = archive.ok_or_else(|| {
        "missing mandatory argument '-archive <asn1_text_file>' (use -help for usage)".to_string()
    })?;

    blast_formatter::run(&FormatOpts {
        archive,
        output,
        outfmt,
        show_gis,
        num_descriptions,
        num_alignments,
        max_target_seqs,
        line_length,
        sort_hits,
        sort_hsps,
        threads,
    })
}

fn main() {
    let raw_args: Vec<String> = env::args().collect();
    let argv0 = raw_args
        .first()
        .and_then(|p| Path::new(p).file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("blastfmt-fast");

    let mut prog: Option<Program> = match argv0 {
        "convert2blastmask" | "convert2blastmask_fast" | "convert2blastmask-fast" => {
            Some(Program::Convert2BlastMask)
        }
        "blast_formatter" | "blast_formatter_fast" | "blast_formatter-fast" => {
            Some(Program::BlastFormatter)
        }
        _ => None,
    };

    let mut rest: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 1usize;
    while i < raw_args.len() {
        if raw_args[i] == "--program" {
            if i + 1 >= raw_args.len() {
                eprintln!("blastfmt-fast error: missing value for --program");
                process::exit(1);
            }
            match raw_args[i + 1].as_str() {
                "convert2blastmask" => prog = Some(Program::Convert2BlastMask),
                "blast_formatter" => prog = Some(Program::BlastFormatter),
                other => {
                    eprintln!("blastfmt-fast error: unknown --program '{other}' (expected convert2blastmask|blast_formatter)");
                    process::exit(1);
                }
            }
            i += 2;
        } else {
            rest.push(raw_args[i].clone());
            i += 1;
        }
    }

    let selected = match prog {
        Some(p) => p,
        None => {
            if rest.is_empty() || rest[0] == "-h" || rest[0] == "-help" || rest[0] == "--help" {
                eprintln!("blastfmt-fast 0.2.0 - clean-room drop-in replacement for NCBI BLAST+ convert2blastmask and blast_formatter");
                eprintln!("Usage: blastfmt-fast --program <convert2blastmask|blast_formatter> [args...]");
                process::exit(if rest.is_empty() { 1 } else { 0 });
            }
            if rest[0] == "-version" || rest[0] == "--version" {
                println!("blastfmt-fast 0.2.0");
                process::exit(0);
            }
            // Infer from signature flags if invoked directly as blastfmt-fast.
            if rest.iter().any(|a| a == "-archive" || a == "-rid") {
                Program::BlastFormatter
            } else {
                Program::Convert2BlastMask
            }
        }
    };

    let res = match selected {
        Program::Convert2BlastMask => run_convert(&rest),
        Program::BlastFormatter => run_formatter(&rest),
    };

    if let Err(e) = res {
        eprintln!("blastfmt-fast error: {e}");
        process::exit(1);
    }
}
