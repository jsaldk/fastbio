use std::env;
use std::io::Write;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use jet2_fast::jet::{run_jet, write_jet_res, JetConfig, JetResult};
use jet2_fast::msa::{filter_and_bin, read_msa};

fn print_usage() {
    eprintln!(
        "jet2-fast 0.1.0 — Pure Rust deterministic JET2 evolutionary trace engine\n\n\
         USAGE:\n\
         \x20 jet2-fast --ali <msa.fasta> -o <prot_jet.res> [OPTIONS]\n\n\
         OPTIONS:\n\
         \x20 --ali, -f <FILE>        Input aligned FASTA or A2M MSA (first seq = query)\n\
         \x20 -o, --output <FILE>     Output JET trace file (<prot>_jet.res)\n\
         \x20 --n-iter, -n <N>        Number of independent trace iterations (default: 2)\n\
         \x20 --n-seqs, -N <N>        Max homolog sequences read from MSA (default: 20000)\n\
         \x20 --seed <U64>            Deterministic RNG seed (default: 0)\n\
         \x20 -t, --threads <N>       Worker threads (default: available CPUs)\n\
         \x20 --min-identity <PCT>    Minimum sequence identity percent (default: 20)\n\
         \x20 --max-identity <PCT>    Maximum sequence identity percent (default: 98)\n\
         \x20 --max-load <N>          Max filtered residues budget (default: 500000)\n\
         \x20 --max-coverage <FLOAT>  Maximum trace coverage fraction (default: 0.99999)\n\
         \x20 --freq-cutoff <FLOAT>   Minimum frequency cutoff (default: 0.0)\n\
         \x20 --chain <ID>            Chain identifier column value (default: A)\n\
         \x20 --cuda-pairs            Offload batched BLOSUM62 pairs (CUDA build)\n\
         \x20 --trace-bits <FILE>     Save exact traces to a new file for parity testing\n\
         \x20 --benchmark-warm <N>    Repeat scoring N times after parity run (requires --trace-bits)\n\
         \x20 --verbose               Print stage timings and pool stats to stderr\n\
         \x20 -h, --help              Print help\n\
         \x20 -v, --version           Print version"
    );
}

fn default_threads() -> usize {
    if let Ok(s) = env::var("JET2_NUM_THREADS") {
        if let Ok(n) = s.parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

// An explicit parity run also captures differences hidden by .res truncation.
fn trace_bits(res: &JetResult) -> Vec<u8> {
    let mut bits = b"JET2BIT1".to_vec();
    bits.extend_from_slice(&(res.query_ungapped.len() as u64).to_le_bytes());
    bits.extend_from_slice(&(res.traces.len() as u64).to_le_bytes());
    for xs in [&res.pc, &res.tr, &res.freq, &res.trace_max]
        .into_iter().chain(res.traces.iter())
    {
        for x in xs {
            bits.extend_from_slice(&x.to_bits().to_le_bytes());
        }
    }
    bits
}

fn main() {
    if let Err(e) = run() {
        eprintln!("jet2-fast error: {}", e);
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Err("missing arguments".to_string());
    }

    let mut cuda_pairs = false;
    let mut bits_path: Option<PathBuf> = None;
    let mut warm = 0usize;
    let mut ali_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut cfg = JetConfig {
        threads: default_threads(),
        ..JetConfig::default()
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-v" | "--version" => {
                println!("jet2-fast 0.1.0");
                return Ok(());
            }
            "--ali" | "-f" => {
                i += 1;
                ali_path = Some(PathBuf::from(args.get(i).ok_or("--ali requires a path")?));
            }
            "-o" | "--output" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("-o/--output requires a path")?));
            }
            "--n-iter" | "-n" => {
                i += 1;
                cfg.n_iter = args
                    .get(i)
                    .ok_or("--n-iter requires an integer")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --n-iter: {}", e))?;
            }
            "--n-seqs" | "-N" => {
                i += 1;
                cfg.n_seqs = args
                    .get(i)
                    .ok_or("--n-seqs requires an integer")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --n-seqs: {}", e))?;
            }
            "--seed" => {
                i += 1;
                cfg.seed = args
                    .get(i)
                    .ok_or("--seed requires an integer")?
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {}", e))?;
            }
            "-t" | "--threads" => {
                i += 1;
                let t = args
                    .get(i)
                    .ok_or("-t/--threads requires an integer")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads: {}", e))?;
                cfg.threads = t.max(1);
            }
            "--min-identity" => {
                i += 1;
                cfg.min_identity = args
                    .get(i)
                    .ok_or("--min-identity requires an integer 0..=100")?
                    .parse::<u8>()
                    .map_err(|e| format!("invalid --min-identity: {}", e))?;
            }
            "--max-identity" => {
                i += 1;
                cfg.max_identity = args
                    .get(i)
                    .ok_or("--max-identity requires an integer 0..=100")?
                    .parse::<u8>()
                    .map_err(|e| format!("invalid --max-identity: {}", e))?;
            }
            "--max-load" => {
                i += 1;
                cfg.max_load = args
                    .get(i)
                    .ok_or("--max-load requires an integer")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-load: {}", e))?;
            }
            "--max-coverage" => {
                i += 1;
                cfg.max_coverage = args
                    .get(i)
                    .ok_or("--max-coverage requires a float")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --max-coverage: {}", e))?;
            }
            "--freq-cutoff" => {
                i += 1;
                cfg.freq_cutoff = args
                    .get(i)
                    .ok_or("--freq-cutoff requires a float")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --freq-cutoff: {}", e))?;
            }
            "--chain" => {
                i += 1;
                cfg.chain = args.get(i).ok_or("--chain requires a string")?.clone();
            }
            "--trace-bits" => {
                i += 1;
                bits_path = Some(PathBuf::from(args.get(i).ok_or("--trace-bits requires a file")?));
            }
            "--benchmark-warm" => {
                i += 1;
                warm = args.get(i).ok_or("--benchmark-warm requires a count")?
                    .parse::<usize>().map_err(|e| format!("invalid --benchmark-warm: {}", e))?;
            }
            "--cuda-pairs" => cuda_pairs = true,
            "--verbose" => {
                cfg.verbose = true;
            }
            other => {
                return Err(format!("unknown argument: {}", other));
            }
        }
        i += 1;
    }

    let ali_p = ali_path.ok_or("missing required --ali <file>")?;
    let out_p = out_path.ok_or("missing required -o <output_jet.res>")?;

    if warm > 0 && bits_path.is_none() {
        return Err("--benchmark-warm requires --trace-bits".into());
    }
    let t0 = Instant::now();
    let msa = read_msa(&ali_p, cfg.n_seqs)?;
    let t_read = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let bins = filter_and_bin(&msa, cfg.min_identity, cfg.max_identity);
    let t_filter = t1.elapsed().as_secs_f64();

    let repeat_bins = (warm > 0).then(|| bins.clone());
    let t2 = Instant::now();
    let res = if cuda_pairs {
        jet2_fast::jet::run_jet_cuda(&msa, bins, &cfg)?
    } else {
        run_jet(&msa, bins, &cfg)?
    };
    let t_jet = t2.elapsed().as_secs_f64();

    write_jet_res(&out_p, &res, &cfg.chain)?;
    if let Some(path) = bits_path {
        let expected = trace_bits(&res);
        std::fs::OpenOptions::new().write(true).create_new(true).open(&path)
            .and_then(|mut file| file.write_all(&expected))
            .map_err(|e| format!("failed to save parity output {}: {}", path.display(), e))?;
        if let Some(all_bins) = repeat_bins {
            // Reuse loaded data and the CUDA context. Time the scoring API only.
            let mut quiet = cfg.clone();
            quiet.verbose = false;
            for _ in 0..warm {
                let fresh = all_bins.clone();
                let start = Instant::now();
                let next = if cuda_pairs {
                    jet2_fast::jet::run_jet_cuda(&msa, fresh, &quiet)?
                } else {
                    run_jet(&msa, fresh, &quiet)?
                };
                let elapsed = start.elapsed().as_nanos();
                if trace_bits(&next) != expected {
                    return Err("unrounded trace mismatch on warm repeat".into());
                }
                eprintln!("jet2-fast: warm_scoring_ns={}", elapsed);
            }
        }
    }
    if cfg.verbose {
        eprintln!(
            "jet2-fast: read {:.3}s, filter {:.3}s, trees {:.3}s, total {:.3}s -> {}",
            t_read,
            t_filter,
            t_jet,
            t0.elapsed().as_secs_f64(),
            out_p.display()
        );
    }
    Ok(())
}
