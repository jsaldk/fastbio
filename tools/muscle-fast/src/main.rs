use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use muscle_fast::cuda_loader::CudaBackend;
use muscle_fast::fasta::{guess_is_nucleo, load_fasta, write_mfa};
use muscle_fast::ffi::{mf_cpu_isa, mf_force_isa};
use muscle_fast::hmm::{HmmParams, MuscleRng};
use muscle_fast::mpc::{run_mpc_align, AlignConfig};
use muscle_fast::pool::effective_threads;
use muscle_fast::tree::TreePerm;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceMode {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CmdMode {
    Align,
    Super5,
}

fn make_rep_filename(pattern: &str, tp: TreePerm, perturb_seed: u32) -> Result<String, String> {
    let pos = pattern
        .find('@')
        .ok_or_else(|| format!("'@' not found in '{}'", pattern))?;
    Ok(format!(
        "{}{}.{}{}",
        &pattern[..pos],
        tp.as_str(),
        perturb_seed,
        &pattern[pos + 1..]
    ))
}

fn print_usage() {
    eprintln!(
        "muscle-fast {} (clean-room Rust + C SIMD + CUDA acceleration of MUSCLE 5.3)\n\
         \n\
         Usage:\n\
           muscle-fast -align <in.fa> -output <out.afa> [options]\n\
           muscle-fast -super5 <in.fa> -output <out.afa> [options]\n\
           muscle-fast -in <in.fa> -out <out.afa> [options]   (MUSCLE v3 alias)\n\
         \n\
         MUSCLE 5.3 options:\n\
           -align <file>       PPP alignment (ProbCons Pair-HMM + consistency)\n\
           -super5 <file>      Super5 alignment (large datasets)\n\
           -output <file>      Output FASTA (or EFA / @ wildcard for ensembles)\n\
           -perm <p>           Guide tree permutation: none|abc|acb|bca|all\n\
           -perturb <seed>     HMM parameter perturbation seed (uint, default 0)\n\
           -replicates <n>     Number of ensemble replicates\n\
           -stratified         Stratified ensemble (4x replicates across perms)\n\
           -diversified        Diversified ensemble (default 100 replicates)\n\
           -consiters <n>      Consistency iterations (default 2)\n\
           -refineiters <n>    Refinement iterations (default 100)\n\
           -threads <n>        Worker threads (clamped to cgroup available_parallelism)\n\
           -input_order        Output sequences in input order\n\
           -tree_order         Output sequences in guide-tree order (default)\n\
           -amino / -nt        Force amino acid or nucleotide alphabet\n\
           -quiet              Suppress progress messages\n\
           -version            Print version\n\
         \n\
         FastBio acceleration options:\n\
           --device auto|cuda|cpu   Compute backend (default: auto)\n\
           --gpu-id <id>            CUDA device index (default: 0)\n\
           --cpu-isa auto|avx512|avx2|base  Force CPU SIMD dispatch level\n\
           --info                   Print detected CPU ISA and CUDA backend\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn isa_name(code: i32) -> &'static str {
    match code {
        3 => "AVX-512 (F/BW/DQ/VL)",
        2 => "AVX2+FMA",
        _ => "x86-64 scalar",
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let mut cmd: Option<CmdMode> = None;
    let mut input_path: Option<String> = None;
    let mut output_pattern: Option<String> = None;
    let mut perm_opt: Option<TreePerm> = None;
    let mut perturb_opt: Option<u32> = None;
    let mut replicates_opt: Option<u32> = None;
    let mut stratified = false;
    let mut diversified = false;
    let mut cons_iters: u32 = 2;
    let mut refine_iters: u32 = 100;
    let mut threads: usize = 0;
    let mut input_order = false;
    let mut force_amino = false;
    let mut force_nt = false;
    let mut quiet = false;
    let mut device = DeviceMode::Auto;
    let mut gpu_id: i32 = 0;
    let mut show_info = false;
    let mut show_version = false;

    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("Missing value for {}", flag))
        };
        let res: Result<(), String> = (|| {
            match a {
                "-h" | "-help" | "--help" => {
                    print_usage();
                    std::process::exit(0);
                }
                "-version" | "--version" => show_version = true,
                "--info" => show_info = true,
                "-align" | "--align" => {
                    cmd = Some(CmdMode::Align);
                    input_path = Some(next(&mut i, a)?);
                }
                "-super5" | "--super5" => {
                    cmd = Some(CmdMode::Super5);
                    input_path = Some(next(&mut i, a)?);
                }
                "-in" => {
                    if cmd.is_none() {
                        cmd = Some(CmdMode::Align);
                    }
                    input_path = Some(next(&mut i, a)?);
                }
                "-output" | "--output" | "-out" => {
                    output_pattern = Some(next(&mut i, a)?);
                }
                "-perm" | "--perm" => {
                    let v = next(&mut i, a)?;
                    perm_opt = Some(
                        TreePerm::parse(&v).ok_or_else(|| format!("Invalid -perm '{}'", v))?,
                    );
                }
                "-perturb" | "--perturb" => {
                    let v = next(&mut i, a)?;
                    perturb_opt = Some(
                        v.parse::<u32>()
                            .map_err(|_| format!("Invalid -perturb '{}'", v))?,
                    );
                }
                "-replicates" | "--replicates" => {
                    let v = next(&mut i, a)?;
                    replicates_opt = Some(
                        v.parse::<u32>()
                            .map_err(|_| format!("Invalid -replicates '{}'", v))?,
                    );
                }
                "-stratified" | "--stratified" => stratified = true,
                "-diversified" | "--diversified" => diversified = true,
                "-consiters" | "--consiters" => {
                    let v = next(&mut i, a)?;
                    cons_iters = v
                        .parse::<u32>()
                        .map_err(|_| format!("Invalid -consiters '{}'", v))?;
                }
                "-refineiters" | "--refineiters" => {
                    let v = next(&mut i, a)?;
                    refine_iters = v
                        .parse::<u32>()
                        .map_err(|_| format!("Invalid -refineiters '{}'", v))?;
                }
                "-threads" | "--threads" | "-t" => {
                    let v = next(&mut i, a)?;
                    threads = v
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid -threads '{}'", v))?;
                }
                "-input_order" => input_order = true,
                "-tree_order" => input_order = false,
                "-amino" => force_amino = true,
                "-nt" => force_nt = true,
                "-quiet" | "--quiet" => quiet = true,
                "--device" => {
                    let v = next(&mut i, a)?;
                    device = match v.as_str() {
                        "auto" => DeviceMode::Auto,
                        "cuda" | "gpu" => DeviceMode::Cuda,
                        "cpu" => DeviceMode::Cpu,
                        _ => return Err(format!("Invalid --device '{}'", v)),
                    };
                }
                "--gpu-id" => {
                    let v = next(&mut i, a)?;
                    gpu_id = v
                        .parse::<i32>()
                        .map_err(|_| format!("Invalid --gpu-id '{}'", v))?;
                }
                "--cpu-isa" => {
                    let v = next(&mut i, a)?;
                    let lvl = match v.as_str() {
                        "auto" => -1,
                        "avx512" => 3,
                        "avx2" => 2,
                        "base" | "scalar" => 0,
                        _ => return Err(format!("Invalid --cpu-isa '{}'", v)),
                    };
                    unsafe { mf_force_isa(lvl) };
                }
                other => return Err(format!("Unknown option '{}'", other)),
            }
            Ok(())
        })();
        if let Err(e) = res {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
        i += 1;
    }

    if show_version {
        println!(
            "muscle-fast {} (MUSCLE 5.3 compatible)",
            env!("CARGO_PKG_VERSION")
        );
        if !show_info && cmd.is_none() {
            return ExitCode::SUCCESS;
        }
    }

    let cuda_backend = match device {
        DeviceMode::Cpu => None,
        DeviceMode::Auto => CudaBackend::try_load(gpu_id),
        DeviceMode::Cuda => match CudaBackend::try_load(gpu_id) {
            Some(c) => Some(c),
            None => {
                eprintln!("ERROR: --device cuda requested, but no CUDA backend/device available");
                return ExitCode::FAILURE;
            }
        },
    };

    if show_info {
        let isa = unsafe { mf_cpu_isa() };
        println!("muscle-fast {}", env!("CARGO_PKG_VERSION"));
        println!("CPU ISA: {} (code {})", isa_name(isa), isa);
        println!("Effective threads: {}", effective_threads(threads));
        if let Some(ref c) = cuda_backend {
            println!(
                "CUDA: {} (sm_{}{}) via {}",
                c.device_name, c.cc_major, c.cc_minor, c.loaded_so
            );
        } else {
            println!("CUDA: unavailable (CPU fallback active)");
        }
        if cmd.is_none() {
            return ExitCode::SUCCESS;
        }
    }

    let cmd = match cmd {
        Some(c) => c,
        None => {
            eprintln!("ERROR: Must specify -align, -super5, or -in");
            return ExitCode::FAILURE;
        }
    };
    let in_file = match input_path {
        Some(p) => PathBuf::from(p),
        None => {
            eprintln!("ERROR: Missing input FASTA");
            return ExitCode::FAILURE;
        }
    };
    let out_pattern = match output_pattern {
        Some(p) if !p.is_empty() => p,
        _ => {
            eprintln!("ERROR: Must set -output");
            return ExitCode::FAILURE;
        }
    };

    let seqs = match load_fasta(&in_file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: Cannot read '{}': {}", in_file.display(), e);
            return ExitCode::FAILURE;
        }
    };

    let mut rng = MuscleRng::new();
    let is_nucleo = if force_nt {
        true
    } else if force_amino {
        false
    } else {
        guess_is_nucleo(&seqs, &mut rng)
    };

    if cmd == CmdMode::Super5 {
        eprintln!("NOTE: -super5 running via accelerated PPP engine (Super5 UClust/Super4 module next)");
    }

    if stratified && diversified {
        eprintln!("ERROR: Cannot set both -stratified and -diversified");
        return ExitCode::FAILURE;
    }
    if (stratified || diversified) && (perm_opt.is_some() || perturb_opt.is_some()) {
        eprintln!("ERROR: Cannot set -perm or -perturb with -stratified or -diversified");
        return ExitCode::FAILURE;
    }

    let mut rep_count: u32 = if stratified {
        4
    } else if diversified {
        100
    } else {
        1
    };
    if let Some(r) = replicates_opt {
        rep_count = r;
    }

    let output_wildcard = out_pattern.contains('@');

    if rep_count == 1 && !stratified {
        let perturb_seed = perturb_opt.unwrap_or(0);
        let tp = perm_opt.unwrap_or(TreePerm::None);
        if tp == TreePerm::All {
            eprintln!("ERROR: -perm all not supported with -align, use -stratified");
            return ExitCode::FAILURE;
        }
        let out_name = if output_wildcard {
            match make_rep_filename(&out_pattern, tp, perturb_seed) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    return ExitCode::FAILURE;
                }
            }
        } else {
            out_pattern.clone()
        };

        let mut hp = HmmParams::from_defaults(is_nucleo);
        if perturb_seed > 0 {
            rng.reset(perturb_seed);
            hp.perturb(perturb_seed, &mut rng);
        }
        let hmm = hp.to_pair_hmm();
        let cfg = AlignConfig {
            cons_iters,
            refine_iters,
            tree_perm: tp,
            input_order,
            threads,
            verbose: !quiet,
        };
        let (msa, timings) = match run_mpc_align(&seqs, &hmm, &cfg, cuda_backend.as_ref()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("ERROR: {}", e);
                return ExitCode::FAILURE;
            }
        };
        if let Err(e) = File::create(&out_name).and_then(|f| {
            let mut bw = BufWriter::with_capacity(1 << 20, f);
            write_mfa(&mut bw, &msa)?;
            bw.flush()
        }) {
            eprintln!("ERROR: Cannot write '{}': {}", out_name, e);
            return ExitCode::FAILURE;
        }
        if !quiet {
            let dev_str = if let Some(ref c) = cuda_backend {
                format!(
                    "CUDA {} (peak VRAM {:.2} MiB)",
                    c.device_name,
                    (c.peak_vram_bytes() as f64) / (1024.0 * 1024.0)
                )
            } else {
                format!(
                    "CPU {} ({}t)",
                    isa_name(unsafe { mf_cpu_isa() }),
                    effective_threads(threads)
                )
            };
            eprintln!(
                "muscle-fast [{}]: {} seqs -> {} cols in {:.3}s (post {:.3}s, tree {:.3}s, cons {:.3}s, prog {:.3}s, ref {:.3}s)",
                dev_str,
                msa.len(),
                msa.first().map(|s| s.seq.len()).unwrap_or(0),
                timings.total_s,
                timings.posteriors_s,
                timings.tree_s,
                timings.consistency_s,
                timings.progressive_s,
                timings.refine_s,
            );
        }
        return ExitCode::SUCCESS;
    }

    // Multi-replicate ensemble
    if stratified {
        if perm_opt.is_some() {
            eprintln!("ERROR: Cannot set both -perm and -stratified");
            return ExitCode::FAILURE;
        }
        rep_count *= 4;
    }

    let mut single_out = if !output_wildcard {
        match File::create(&out_pattern) {
            Ok(f) => Some(BufWriter::with_capacity(1 << 20, f)),
            Err(e) => {
                eprintln!("ERROR: Cannot create '{}': {}", out_pattern, e);
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    for rep_idx in 0..rep_count {
        let perturb_seed = if stratified { rep_idx / 4 } else { rep_idx };
        let tp = perm_opt.unwrap_or_else(|| TreePerm::from_index(rep_idx));
        let mut hp = HmmParams::from_defaults(is_nucleo);
        if perturb_seed > 0 {
            rng.reset(perturb_seed);
            hp.perturb(perturb_seed, &mut rng);
        }
        let hmm = hp.to_pair_hmm();
        let cfg = AlignConfig {
            cons_iters,
            refine_iters,
            tree_perm: tp,
            input_order,
            threads,
            verbose: !quiet,
        };
        let (msa, _timings) = match run_mpc_align(&seqs, &hmm, &cfg, cuda_backend.as_ref()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("ERROR: replicate {}: {}", rep_idx, e);
                return ExitCode::FAILURE;
            }
        };
        if output_wildcard {
            let fname = match make_rep_filename(&out_pattern, tp, perturb_seed) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = File::create(&fname).and_then(|f| {
                let mut bw = BufWriter::with_capacity(1 << 20, f);
                write_mfa(&mut bw, &msa)?;
                bw.flush()
            }) {
                eprintln!("ERROR: Cannot write '{}': {}", fname, e);
                return ExitCode::FAILURE;
            }
        } else if let Some(ref mut bw) = single_out {
            if let Err(e) = writeln!(bw, "<{}.{}", tp.as_str(), perturb_seed)
                .and_then(|_| write_mfa(bw, &msa))
            {
                eprintln!("ERROR: write failed: {}", e);
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(ref mut bw) = single_out {
        let _ = bw.flush();
    }
    ExitCode::SUCCESS
}
