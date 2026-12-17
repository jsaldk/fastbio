use anyhow::{bail, Context, Result};
use plmc_cuda::{format_device_info, run_plmc, DevicePref, PlmcOptions, Precision};
use std::env;
use std::path::PathBuf;
use std::process;

const USAGE: &str = "\
plmc-cuda — Pure Rust + C + CUDA exact-parity rewrite of PLMC

Usage:
      plmc-cuda [options] alignmentfile
      plmc-cuda -c couplingsfile alignmentfile
      plmc-cuda -o paramfile -c couplingsfile alignmentfile
      plmc-cuda --info
      plmc-cuda [-h | --help]

    Required input:
      alignmentfile                    MSA in FASTA, A2M, or A3M format (plain or .gz)

    Options, output:
      -c  --couplings  couplingsfile   Save APC-corrected coupling scores (text)
      -o  --output     paramfile       Save estimated parameters (PLMC binary format)

    Options, alignment processing:
      -s  --scale      <value>         Sequence weights: neighborhood weight [s > 0] (default 1.0)
      -t  --theta      <value>         Sequence weights: neighborhood divergence [0..1] (default 0.20)
          --a3m                        Force stripping A3M lowercase/dot insert characters

    Options, MAP estimation (L-BFGS, default):
      -lh --lambdah    <value>         Set L2 lambda for fields h_i (default 0.01)
      -le --lambdae    <value>         Set L2 lambda for couplings e_ij (default 100.0)
      -lg --lambdag    <value>         Set group L1/L2 lambda for couplings e_ij (default 0.0)
      -ee --estimatele                 Two-pass iterative Zero-APC hyperparameter estimation

    Options, general (drop-in PLMC compatible):
          --fast                       Fast k-consensus weights and Adam SGD
      -a  --alphabet   <alphabet>      Alternative character set (default: -ACDEFGHIKLMNPQRSTVWY)
      -f  --focus      <identifier>    Select only uppercase, non-gapped sites from focus sequence
      -g  --gapignore  (--gapreduce)   Exclude first alphabet character from potential calculations
      -m  --maxiter    <int>           Maximum number of iterations (0 = unbounded)
      -n  --ncores     [<number>|max]  Maximum CPU threads (alias: --threads)

    Options, plmc-cuda acceleration:
          --device     <auto|cuda|cpu> Execution backend (default: auto)
          --gpu-id     <int>           CUDA device ordinal (default: 0)
          --precision  <fp64|fp32|tf32|fp16>  Compute precision (default: fp64; reductions always fp64)
      -q  --quiet                      Suppress progress table on stderr
          --info                       Print detected CPU ISA and CUDA GPU info and exit
      -V  --version                    Print version and exit
      -h  --help                       Show this help message
";

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<String> {
    if *idx + 1 >= args.len() {
        bail!("Missing value for option {}", flag);
    }
    *idx += 1;
    Ok(args[*idx].clone())
}

fn parse_args(args: &[String]) -> Result<Option<PlmcOptions>> {
    if args.len() <= 1 {
        eprint!("{}", USAGE);
        process::exit(1);
    }

    let mut opts = PlmcOptions::default();
    let mut show_info = false;
    let mut align_file: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                eprint!("{}", USAGE);
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("plmc-cuda {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "--info" => {
                show_info = true;
            }
            "-o" | "--output" => {
                opts.output_file = Some(PathBuf::from(next_arg(args, &mut i, a)?));
            }
            "-c" | "--couplings" => {
                opts.couplings_file = Some(PathBuf::from(next_arg(args, &mut i, a)?));
            }
            "-a" | "--alphabet" => {
                opts.alphabet = next_arg(args, &mut i, a)?;
                opts.is_default_aa = false;
            }
            "-lh" | "--lambdah" => {
                let v = next_arg(args, &mut i, a)?;
                opts.lambda_h = v.parse().with_context(|| format!("Invalid {a}: {v}"))?;
            }
            "-le" | "--lambdae" => {
                let v = next_arg(args, &mut i, a)?;
                opts.lambda_e = v.parse().with_context(|| format!("Invalid {a}: {v}"))?;
            }
            "-lg" | "--lambdag" => {
                let v = next_arg(args, &mut i, a)?;
                opts.lambda_group = v.parse().with_context(|| format!("Invalid {a}: {v}"))?;
            }
            "-t" | "--theta" => {
                let v = next_arg(args, &mut i, a)?;
                opts.theta = v.parse().with_context(|| format!("Invalid {a}: {v}"))?;
            }
            "-s" | "--scale" => {
                let v = next_arg(args, &mut i, a)?;
                opts.scale = v.parse().with_context(|| format!("Invalid {a}: {v}"))?;
            }
            "-m" | "--maxiter" => {
                let v = next_arg(args, &mut i, a)?;
                let m: i64 = v.parse().with_context(|| format!("Invalid {a}: {v}"))?;
                opts.max_iter = if m <= 0 { 0 } else { m as usize };
            }
            "-i" | "--independent" => {
                eprintln!("Independent model not yet implemented");
                return Ok(None);
            }
            "-g" | "--gapreduce" | "--gapignore" => {
                opts.gap_reduce = true;
            }
            "-ee" | "--estimatele" => {
                opts.zero_apc = true;
            }
            "-f" | "--focus" => {
                opts.target = Some(next_arg(args, &mut i, a)?);
            }
            "--fast" => {
                opts.fast_mode = true;
            }
            "--a3m" => {
                opts.force_a3m = true;
            }
            "-q" | "--quiet" => {
                opts.quiet = true;
            }
            "-n" | "--ncores" | "--threads" => {
                let v = next_arg(args, &mut i, a)?;
                if v.eq_ignore_ascii_case("max") {
                    opts.n_threads = None;
                } else {
                    let nt: isize = v.parse().with_context(|| format!("Invalid {a}: {v}"))?;
                    opts.n_threads = Some(if nt < 1 { 1 } else { nt as usize });
                }
            }
            "--device" => {
                let v = next_arg(args, &mut i, a)?;
                opts.device = match v.to_ascii_lowercase().as_str() {
                    "auto" => DevicePref::Auto,
                    "cuda" | "gpu" => DevicePref::Cuda,
                    "cpu" => DevicePref::Cpu,
                    _ => bail!("Invalid --device '{}': expected auto, cuda, or cpu", v),
                };
            }
            "--gpu-id" | "--device-id" => {
                let v = next_arg(args, &mut i, a)?;
                opts.gpu_id = v.parse().with_context(|| format!("Invalid {a}: {v}"))?;
            }
            "--precision" => {
                let v = next_arg(args, &mut i, a)?;
                opts.precision = match v.to_ascii_lowercase().as_str() {
                    "fp64" | "f64" | "double" => Precision::Fp64,
                    "fp32" | "f32" | "float" => Precision::Fp32,
                    "tf32" => Precision::Tf32,
                    "fp16" | "f16" | "half" => Precision::Fp16,
                    _ => bail!("Invalid --precision '{}': expected fp64, fp32, tf32, or fp16", v),
                };
            }
            other => {
                if other.starts_with('-') {
                    bail!("Unknown option: {}", other);
                }
                align_file = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }

    if let Some(nt) = opts.n_threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(nt).build_global();
    }

    if show_info {
        println!("{}", format_device_info(opts.gpu_id));
        return Ok(None);
    }

    match align_file {
        Some(p) => {
            opts.align_file = p;
            Ok(Some(opts))
        }
        None => bail!("Missing alignmentfile argument (use -h for help)"),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match parse_args(&args) {
        Ok(None) => {}
        Ok(Some(opts)) => {
            if let Err(e) = run_plmc(&opts) {
                eprintln!("plmc-cuda error: {:#}", e);
                process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("plmc-cuda argument error: {:#}", e);
            process::exit(1);
        }
    }
}
