mod capnp;
mod commands;
mod math;
mod seqio;
mod simd;
mod sketch;

use capnp::{write_msh, AA_ALPHABET, DNA_ALPHABET};
use commands::{
    expand_input_files, run_dist, run_info, run_paste, run_screen, run_triangle, DistOptions,
    InfoMode, ScreenOptions, TriangleOptions,
};
use sketch::{sketch_files, SketchParams};
use std::process;

const VERSION: &str = "2.1";

fn parse_size_suffix(s: &str) -> Result<u64, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty size argument".to_string());
    }
    let last = s.as_bytes()[s.len() - 1];
    let (num_str, mult): (&str, f64) = match last {
        b'k' | b'K' => (&s[..s.len() - 1], 1e3),
        b'm' | b'M' => (&s[..s.len() - 1], 1e6),
        b'g' | b'G' => (&s[..s.len() - 1], 1e9),
        b't' | b'T' => (&s[..s.len() - 1], 1e12),
        _ => (s, 1.0),
    };
    let val: f64 = num_str
        .parse()
        .map_err(|_| format!("invalid size value: '{}'", s))?;
    if val < 0.0 || !val.is_finite() {
        return Err(format!("invalid size value: '{}'", s));
    }
    Ok((val * mult) as u64)
}

fn parse_u32(s: &str, flag: &str) -> Result<u32, String> {
    s.parse::<u32>()
        .map_err(|_| format!("invalid integer for {}: '{}'", flag, s))
}

fn parse_f64(s: &str, flag: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .map_err(|_| format!("invalid number for {}: '{}'", flag, s))
}

fn print_main_help() {
    println!(
        "\nMash version {} (mash-fast, SIMD: {})\n\n\
Usage:\n\n\
  mash <command> [options] [arguments ...]\n\n\
Commands:\n\n\
  bounds    Print a table of Mash error bounds.\n\
  dist      Estimate the distance of query sequences to references.\n\
  info      Display information about sketch files.\n\
  paste     Create a single sketch file from multiple sketch files.\n\
  screen    Determine whether query sequences are within a larger pool of\n\
            sequences.\n\
  sketch    Create sketches (reduced representations for fast operations).\n\
  triangle  Estimate a lower-triangular distance matrix.\n",
        VERSION,
        simd::simd_level_name()
    );
}

fn print_sketch_help() {
    println!(
        "\nVersion: {}\n\n\
Usage:\n\n\
  mash sketch [options] <input> [<input>] ...\n\n\
Options:\n\
  -h         Help\n\
  -p <int>   Parallelism (threads) [1]\n\
  -l         List input (one path per line)\n\
  -o <path>  Output prefix ('.msh' appended)\n\
  -I <text>  ID field for sketch\n\
  -C <text>  Comment field for sketch\n\
  -k <int>   K-mer size (1-32) [21]\n\
  -s <int>   Sketch size [1000]\n\
  -i         Sketch individual sequences\n\
  -S <int>   Hash seed [42]\n\
  -w <num>   Probability threshold for low k-mer warning [0.01]\n\
  -r         Input is a read set\n\
  -b <size>  Bloom filter size (implies -r)\n\
  -m <int>   Minimum copies of each k-mer (implies -r) [1]\n\
  -c <num>   Target coverage (implies -r)\n\
  -g <size>  Genome size (implies -r)\n\
  -n         Preserve strand (non-canonical)\n\
  -a         Amino acid alphabet (implies -n, -k 9)\n\
  -z <text>  Custom alphabet (implies -n)\n\
  -Z         Preserve case in k-mers and alphabet\n",
        VERSION
    );
}

fn print_dist_help() {
    println!(
        "\nVersion: {}\n\n\
Usage:\n\n\
  mash dist [options] <reference> <query> [<query>] ...\n\n\
Options:\n\
  -h         Help\n\
  -p <int>   Parallelism (threads) [1]\n\
  -l         List input for queries\n\
  -t         Tabular output\n\
  -v <num>   Maximum p-value to report [1.0]\n\
  -d <num>   Maximum distance to report [1.0]\n\
  -k/-s/-i/-S/-w/-r/-b/-m/-c/-g/-n/-a/-z/-Z  Sketching options for sequence inputs\n",
        VERSION
    );
}

fn print_triangle_help() {
    println!(
        "\nVersion: {}\n\n\
Usage:\n\n\
  mash triangle [options] <seq1> [<seq2>] ...\n\n\
Options:\n\
  -h         Help\n\
  -p <int>   Parallelism (threads) [1]\n\
  -l         List input\n\
  -C         Use comment fields for sequence names instead of IDs\n\
  -E         Output edge list instead of Phylip matrix\n\
  -k/-s/-i/-S/-w/-r/-b/-m/-c/-g/-n/-a/-z/-Z  Sketching options\n",
        VERSION
    );
}

fn print_screen_help() {
    println!(
        "\nVersion: {}\n\n\
Usage:\n\n\
  mash screen [options] <queries>.msh <pool> [<pool>] ...\n\n\
Options:\n\
  -h         Help\n\
  -p <int>   Parallelism (threads) [1]\n\
  -w         Winner-takes-all strategy\n\
  -i <num>   Minimum identity to report (-1 to 1) [0]\n\
  -v <num>   Maximum p-value to report (0 to 1) [1.0]\n",
        VERSION
    );
}

fn print_info_help() {
    println!(
        "\nVersion: {}\n\n\
Usage:\n\n\
  mash info [options] <sketch>\n\n\
Options:\n\
  -h         Help\n\
  -H         Header only\n\
  -t         Tabular output\n\
  -c         Show hash count histograms\n\
  -d         Dump sketches in JSON format\n",
        VERSION
    );
}

fn print_paste_help() {
    println!(
        "\nVersion: {}\n\n\
Usage:\n\n\
  mash paste [options] <out_prefix> <sketch> [<sketch>] ...\n\n\
Options:\n\
  -h         Help\n\
  -l         Input files are lists of file names\n",
        VERSION
    );
}

fn print_bounds_help() {
    println!(
        "\nVersion: {}\n\n\
Usage:\n\n\
  mash bounds [options]\n\n\
Options:\n\
  -h         Help\n\
  -k <int>   k-mer size (1-32) [21]\n\
  -p <num>   Probability (0-1) [0.99]\n",
        VERSION
    );
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing argument for {}", flag))
}

/// Parse shared sketching flags; returns `Ok(true)` if `flag` was consumed.
fn try_parse_sketch_flag(
    flag: &str,
    args: &[String],
    i: &mut usize,
    params: &mut SketchParams,
    k_explicit: &mut bool,
) -> Result<bool, String> {
    match flag {
        "-p" => {
            let v = next_arg(args, i, "-p")?;
            params.threads = parse_u32(&v, "-p")?.max(1) as usize;
        }
        "-k" => {
            let v = next_arg(args, i, "-k")?;
            let k = parse_u32(&v, "-k")?;
            if !(1..=32).contains(&k) {
                return Err(format!("k-mer size must be in 1..=32 (got {})", k));
            }
            params.kmer_size = k;
            *k_explicit = true;
        }
        "-s" => {
            let v = next_arg(args, i, "-s")?;
            params.sketch_size = parse_u32(&v, "-s")?;
        }
        "-S" => {
            let v = next_arg(args, i, "-S")?;
            params.seed = parse_u32(&v, "-S")?;
        }
        "-i" => {
            params.individual = true;
        }
        "-w" => {
            let v = next_arg(args, i, "-w")?;
            params.warning_prob = parse_f64(&v, "-w")?;
        }
        "-r" => {
            params.reads = true;
        }
        "-b" => {
            let v = next_arg(args, i, "-b")?;
            params.bloom_size = parse_size_suffix(&v)?;
            params.reads = true;
        }
        "-m" => {
            let v = next_arg(args, i, "-m")?;
            params.min_copies = parse_u32(&v, "-m")?;
            params.reads = true;
        }
        "-c" => {
            let v = next_arg(args, i, "-c")?;
            params.target_cov = parse_f64(&v, "-c")?;
            params.reads = true;
        }
        "-g" => {
            let v = next_arg(args, i, "-g")?;
            params.genome_size = parse_size_suffix(&v)?;
            params.reads = true;
        }
        "-n" => {
            params.noncanonical = true;
        }
        "-a" => {
            params.alphabet = AA_ALPHABET.to_string();
            params.noncanonical = true;
            if !*k_explicit {
                params.kmer_size = 9;
            }
        }
        "-z" => {
            let v = next_arg(args, i, "-z")?;
            params.alphabet = v;
            params.noncanonical = true;
        }
        "-Z" => {
            params.preserve_case = true;
        }
        "-I" => {
            params.id_override = Some(next_arg(args, i, "-I")?);
        }
        "-C" => {
            params.comment_override = Some(next_arg(args, i, "-C")?);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn finalize_sketch_params(params: &mut SketchParams) -> Result<(), String> {
    if params.individual && params.reads {
        return Err("options -i and -r are incompatible".to_string());
    }
    // Normalize alphabet string (deduplicate + sort, uppercase if !preserve_case, matching Mash v2.1)
    if !params.preserve_case && params.alphabet != DNA_ALPHABET && params.alphabet != AA_ALPHABET {
        let mut chars: Vec<u8> = params
            .alphabet
            .bytes()
            .map(|b| b.to_ascii_uppercase())
            .collect();
        chars.sort_unstable();
        chars.dedup();
        params.alphabet = String::from_utf8(chars).unwrap_or_else(|_| DNA_ALPHABET.to_string());
    }
    params.recompute_use64();
    Ok(())
}

fn cmd_sketch(args: &[String]) -> Result<(), String> {
    let mut params = SketchParams::default();
    let mut k_explicit = false;
    let mut list_input = false;
    let mut out_prefix: Option<String> = None;
    let mut inputs: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            print_sketch_help();
            return Ok(());
        } else if a == "-l" {
            list_input = true;
        } else if a == "-o" {
            out_prefix = Some(next_arg(args, &mut i, "-o")?);
        } else if a == "--" {
            inputs.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            if !try_parse_sketch_flag(a, args, &mut i, &mut params, &mut k_explicit)? {
                return Err(format!("Unrecognized option: {}", a));
            }
        } else {
            inputs.push(a.clone());
        }
        i += 1;
    }

    if inputs.is_empty() {
        print_sketch_help();
        return Err("no input files specified".to_string());
    }
    finalize_sketch_params(&mut params)?;

    let files = expand_input_files(&inputs, list_input).map_err(|e| e.to_string())?;
    if files.is_empty() {
        return Err("no input files found".to_string());
    }

    let out_path = match out_prefix {
        Some(p) => {
            if p.ends_with(".msh") {
                p
            } else {
                format!("{}.msh", p)
            }
        }
        None => {
            if files[0] == "-" {
                "stdin.msh".to_string()
            } else {
                format!("{}.msh", files[0])
            }
        }
    };

    if !params.reads && files.len() == 1 {
        eprintln!("Sketching {}...", files[0]);
    }
    let sf = sketch_files(&files, &params).map_err(|e| e.to_string())?;
    eprintln!("Writing to {}...", out_path);
    write_msh(&out_path, &sf).map_err(|e| e.to_string())?;
    Ok(())
}

fn cmd_dist(args: &[String]) -> Result<(), String> {
    let mut params = SketchParams::default();
    let mut k_explicit = false;
    let mut list_input = false;
    let mut tabular = false;
    let mut max_pvalue = 1.0f64;
    let mut max_distance = 1.0f64;
    let mut pos_args: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            print_dist_help();
            return Ok(());
        } else if a == "-l" {
            list_input = true;
        } else if a == "-t" {
            tabular = true;
        } else if a == "-v" {
            let v = next_arg(args, &mut i, "-v")?;
            max_pvalue = parse_f64(&v, "-v")?;
        } else if a == "-d" {
            let v = next_arg(args, &mut i, "-d")?;
            max_distance = parse_f64(&v, "-d")?;
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            if a == "-C" || a == "-I" {
                return Err(format!("Unrecognized option: {}", a));
            }
            if !try_parse_sketch_flag(a, args, &mut i, &mut params, &mut k_explicit)? {
                return Err(format!("Unrecognized option: {}", a));
            }
        } else {
            pos_args.push(a.clone());
        }
        i += 1;
    }

    if pos_args.len() < 2 {
        print_dist_help();
        return Err("mash dist requires <reference> and at least one <query>".to_string());
    }
    finalize_sketch_params(&mut params)?;

    let threads = params.threads;
    let opts = DistOptions {
        threads,
        max_pvalue,
        max_distance,
        tabular,
        list_input,
        sketch_params: params,
    };
    run_dist(&pos_args[0], &pos_args[1..], &opts).map_err(|e| e.to_string())
}

fn cmd_triangle(args: &[String]) -> Result<(), String> {
    let mut params = SketchParams::default();
    let mut k_explicit = false;
    let mut list_input = false;
    let mut use_comment = false;
    let mut edge_list = false;
    let mut pos_args: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            print_triangle_help();
            return Ok(());
        } else if a == "-l" {
            list_input = true;
        } else if a == "-C" {
            use_comment = true;
        } else if a == "-E" {
            edge_list = true;
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            if a == "-I" {
                return Err(format!("Unrecognized option: {}", a));
            }
            if !try_parse_sketch_flag(a, args, &mut i, &mut params, &mut k_explicit)? {
                return Err(format!("Unrecognized option: {}", a));
            }
        } else {
            pos_args.push(a.clone());
        }
        i += 1;
    }

    if pos_args.is_empty() {
        print_triangle_help();
        return Err("mash triangle requires at least one input".to_string());
    }
    finalize_sketch_params(&mut params)?;

    let threads = params.threads;
    let opts = TriangleOptions {
        threads,
        use_comment,
        edge_list,
        list_input,
        sketch_params: params,
    };
    run_triangle(&pos_args, &opts).map_err(|e| e.to_string())
}

fn cmd_screen(args: &[String]) -> Result<(), String> {
    let mut threads = 1usize;
    let mut winner_takes_all = false;
    let mut min_identity = 0.0f64;
    let mut max_pvalue = 1.0f64;
    let mut pos_args: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            print_screen_help();
            return Ok(());
        } else if a == "-p" {
            let v = next_arg(args, &mut i, "-p")?;
            threads = parse_u32(&v, "-p")?.max(1) as usize;
        } else if a == "-w" {
            winner_takes_all = true;
        } else if a == "-i" {
            let v = next_arg(args, &mut i, "-i")?;
            min_identity = parse_f64(&v, "-i")?;
        } else if a == "-v" {
            let v = next_arg(args, &mut i, "-v")?;
            max_pvalue = parse_f64(&v, "-v")?;
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            return Err(format!("Unrecognized option: {}", a));
        } else {
            pos_args.push(a.clone());
        }
        i += 1;
    }

    if pos_args.len() < 2 {
        print_screen_help();
        return Err("mash screen requires <queries>.msh and at least one <pool>".to_string());
    }

    let opts = ScreenOptions {
        threads,
        winner_takes_all,
        min_identity,
        max_pvalue,
    };
    run_screen(&pos_args[0], &pos_args[1..], &opts).map_err(|e| e.to_string())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let mut mode = InfoMode::Default;
    let mut pos_args: Vec<String> = Vec::new();

    for a in args {
        match a.as_str() {
            "-h" | "--help" => {
                print_info_help();
                return Ok(());
            }
            "-H" => {
                if mode != InfoMode::Default {
                    return Err("incompatible mash info options".to_string());
                }
                mode = InfoMode::HeaderOnly;
            }
            "-t" => {
                if mode != InfoMode::Default {
                    return Err("incompatible mash info options".to_string());
                }
                mode = InfoMode::Tabular;
            }
            "-c" => {
                if mode != InfoMode::Default {
                    return Err("incompatible mash info options".to_string());
                }
                mode = InfoMode::Counts;
            }
            "-d" => {
                if mode != InfoMode::Default {
                    return Err("incompatible mash info options".to_string());
                }
                mode = InfoMode::DumpJson;
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("Unrecognized option: {}", s));
            }
            _ => pos_args.push(a.clone()),
        }
    }

    if pos_args.len() != 1 {
        print_info_help();
        return Err("mash info requires exactly one <sketch> file".to_string());
    }
    run_info(&pos_args[0], mode).map_err(|e| e.to_string())
}

fn cmd_paste(args: &[String]) -> Result<(), String> {
    let mut list_input = false;
    let mut pos_args: Vec<String> = Vec::new();

    for a in args {
        match a.as_str() {
            "-h" | "--help" => {
                print_paste_help();
                return Ok(());
            }
            "-l" => list_input = true,
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("Unrecognized option: {}", s));
            }
            _ => pos_args.push(a.clone()),
        }
    }

    if pos_args.len() < 2 {
        print_paste_help();
        return Err("mash paste requires <out_prefix> and at least one <sketch>".to_string());
    }
    run_paste(&pos_args[0], &pos_args[1..], list_input).map_err(|e| e.to_string())
}

fn cmd_bounds(args: &[String]) -> Result<(), String> {
    let mut k = 21u32;
    let mut p = 0.99f64;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_bounds_help();
                return Ok(());
            }
            "-k" => {
                let v = next_arg(args, &mut i, "-k")?;
                k = parse_u32(&v, "-k")?;
            }
            "-p" => {
                let v = next_arg(args, &mut i, "-p")?;
                p = parse_f64(&v, "-p")?;
            }
            _ => return Err(format!("Unrecognized option: {}", a)),
        }
        i += 1;
    }
    math::run_bounds(k, p);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_main_help();
        return;
    }

    let res = match args[1].as_str() {
        "--version" | "-v" => {
            println!("{}", VERSION);
            Ok(())
        }
        "--license" => {
            println!("mash-fast (BSD-3-Clause) — clean-room drop-in replacement for Mash v2.1.");
            println!("Original Mash algorithm: Ondov et al., Genome Biology 2016 (BSD-3-Clause).");
            Ok(())
        }
        "-h" | "--help" => {
            print_main_help();
            Ok(())
        }
        "sketch" => cmd_sketch(&args[2..]),
        "dist" => cmd_dist(&args[2..]),
        "triangle" => cmd_triangle(&args[2..]),
        "screen" => cmd_screen(&args[2..]),
        "info" => cmd_info(&args[2..]),
        "paste" => cmd_paste(&args[2..]),
        "bounds" => cmd_bounds(&args[2..]),
        other => Err(format!(
            "Unrecognized command: '{}'. Run 'mash -h' for usage.",
            other
        )),
    };

    if let Err(e) = res {
        eprintln!("ERROR: {}", e);
        process::exit(1);
    }
}
