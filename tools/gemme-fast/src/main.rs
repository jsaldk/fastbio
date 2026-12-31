use std::env;
use std::path::{Path, PathBuf};
use std::process;

use std::time::Instant;

use gemme_fast::cuda::Gpu;
use gemme_fast::engine::{
    column_stats_cpu, finish_gemme_wt, trace_squared, trace_squared_len, CpuSimd,
};
use gemme_fast::io::{
    open_fasta_query, read_fasta_alignment, read_jet_trace, read_mutations,
    stream_fasta_column_stats_cpu, write_conservation_table, write_matrix_20x_npos,
    write_named_vector,
};
use gemme_fast::tables::ReducedAlphabet;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    eprintln!(
        "gemme-fast {VERSION} — Pure Rust + SIMD GEMME prediction engine\n\n\
         USAGE:\n\
         \x20 gemme-fast --ali <ali.fasta> --jet-res <prot_jet.res> [OPTIONS]\n\
         \x20 gemme-fast --compute-pred <prot> <ali.fasta> <TRUE|FALSE> <mutFile|none> [-t N]\n\n\
         OPTIONS:\n\
         \x20 --ali <FILE>            Input MSA in FASTA format (first seq = ungapped query)\n\
         \x20 --jet-res <FILE>        JET evolutionary trace file (<prot>_jet.res)\n\
         \x20 --prot <NAME>           Output prefix (default: extracted from query FASTA header)\n\
         \x20 --out-dir <DIR>         Output directory (default: current working directory)\n\
         \x20 -m, --mutations <FILE>  Mutation list file (default: all single mutants)\n\
         \x20 --alpha <FLOAT>         Combined model weight alpha (default: 0.6)\n\
         \x20 --alphabet <NAME|FILE>  Reduced alphabet (default: lz-bl.7)\n\
         \x20 --thresh <FLOAT>        Epistatic min-distance gap threshold (default: 5.0)\n\
         \x20 -t, --threads <N>       Number of worker threads (default: available CPUs)\n\
         \x20 --no-aux                Skip writing PSSM and conservation auxiliary tables\n\
         \x20 --device <auto|cuda|cpu> Compute device (default: auto = CUDA for large alignments\n\
         \x20                         when a GPU backend loads, else CPU; results are identical)\n\
         \x20 --gpu <ID>              CUDA device index (default: 0)\n\
         \x20 --verbose               Print backend and stage timings to stderr\n\
         \x20 -h, --help              Print help\n\
         \x20 -v, --version           Print version"
    );
}

fn default_threads() -> usize {
    if let Ok(s) = env::var("GEMME_NUM_THREADS") {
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

/// `--device auto` cost model. The CUDA backend's kernels take ~1 ms per 60 M alignment cells,
/// but creating a CUDA context costs ~0.5 s per process, so the GPU only pays off when the CPU
/// column pass is predicted to take longer than this many seconds.
const AUTO_GPU_MIN_CPU_SECONDS: f64 = 1.0;
/// Measured single-core CPU cost of the column pass per alignment cell (AVX2 / AVX-512 nodes).
const CPU_SECONDS_PER_CELL: f64 = 4e-9;

/// Predicted CPU seconds of the column pass on `threads` threads (capped by the CPUs this
/// process may actually run on, e.g. under `taskset` or a cgroup quota).
fn predicted_cpu_seconds(cells: usize, threads: usize) -> f64 {
    let usable = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    cells as f64 * CPU_SECONDS_PER_CELL / threads.min(usable).max(1) as f64
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Device {
    Auto,
    Cuda,
    Cpu,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("gemme-fast error: {}", e);
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Err("missing arguments".to_string());
    }

    let mut ali_path: Option<PathBuf> = None;
    let mut jet_res_path: Option<PathBuf> = None;
    let mut prot_override: Option<String> = None;
    let mut out_dir = PathBuf::from(".");
    let mut mut_file: Option<PathBuf> = None;
    let mut alpha = 0.6f64;
    let mut thresh = 5.0f64;
    let mut alphabet_spec = String::from("lz-bl.7");
    let mut num_threads = default_threads();
    let mut write_aux = true;
    let mut device = Device::Auto;
    let mut gpu_id = 0i32;
    let mut verbose = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-v" | "--version" => {
                println!("gemme-fast {VERSION}");
                return Ok(());
            }
            "--compute-pred" => {
                // Drop-in replacement for: Rscript computePred.R <prot> <aliFile> <TRUE|FALSE> <mutFile|none>
                if i + 4 >= args.len() {
                    return Err("--compute-pred requires 4 arguments: <prot> <aliFile> <TRUE|FALSE> <mutFile|none>".to_string());
                }
                let prot = args[i + 1].clone();
                ali_path = Some(PathBuf::from(&args[i + 2]));
                let simple = args[i + 3].eq_ignore_ascii_case("true");
                if !simple && args[i + 4] != "none" && !args[i + 4].is_empty() {
                    mut_file = Some(PathBuf::from(&args[i + 4]));
                }
                jet_res_path = Some(PathBuf::from(format!("{}_jet.res", prot)));
                prot_override = Some(prot);
                i += 5;
            }
            "--ali" => {
                i += 1;
                ali_path = Some(PathBuf::from(args.get(i).ok_or("--ali requires a path")?));
                i += 1;
            }
            "--jet-res" => {
                i += 1;
                jet_res_path = Some(PathBuf::from(args.get(i).ok_or("--jet-res requires a path")?));
                i += 1;
            }
            "--prot" => {
                i += 1;
                prot_override = Some(args.get(i).ok_or("--prot requires a name")?.clone());
                i += 1;
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("--out-dir requires a path")?);
                i += 1;
            }
            "-m" | "--mutations" => {
                i += 1;
                let s = args.get(i).ok_or("-m/--mutations requires a path")?;
                if !s.is_empty() && s != "none" {
                    mut_file = Some(PathBuf::from(s));
                }
                i += 1;
            }
            "--alpha" => {
                i += 1;
                alpha = args
                    .get(i)
                    .ok_or("--alpha requires a float")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --alpha: {}", e))?;
                i += 1;
            }
            "--thresh" => {
                i += 1;
                thresh = args
                    .get(i)
                    .ok_or("--thresh requires a float")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --thresh: {}", e))?;
                i += 1;
            }
            "--alphabet" => {
                i += 1;
                alphabet_spec = args.get(i).ok_or("--alphabet requires a name or path")?.clone();
                i += 1;
            }
            "-t" | "--threads" => {
                i += 1;
                num_threads = args
                    .get(i)
                    .ok_or("-t/--threads requires an integer")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads: {}", e))?;
                if num_threads == 0 {
                    num_threads = 1;
                }
                i += 1;
            }
            "--device" => {
                i += 1;
                device = match args.get(i).map(|s| s.as_str()) {
                    Some("auto") => Device::Auto,
                    Some("cuda") | Some("gpu") => Device::Cuda,
                    Some("cpu") => Device::Cpu,
                    other => return Err(format!("invalid --device {:?}: expected auto, cuda or cpu", other)),
                };
                i += 1;
            }
            "--gpu" => {
                i += 1;
                gpu_id = args
                    .get(i)
                    .ok_or("--gpu requires a device index")?
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --gpu: {}", e))?;
                i += 1;
            }
            "--verbose" => {
                verbose = true;
                i += 1;
            }
            "--no-aux" => {
                write_aux = false;
                i += 1;
            }
            other => {
                return Err(format!("unknown argument: {}", other));
            }
        }
    }

    let t_start = Instant::now();
    let ali_p = ali_path.ok_or("missing required --ali <file>")?;
    // Create the CUDA context on a helper thread while the alignment is parsed ONLY when GPU
    // execution is actually requested or viable (`--device cuda`, or `--device auto` on a large
    // input with a candidate CUDA library present). Otherwise use the zero-materialization
    // fused streaming CPU path so peak RSS stays bounded O(threads * 256 KiB) and FASTA parsing
    // runs in parallel across all cores.
    let fasta_bytes = std::fs::metadata(&ali_p).map(|m| m.len() as usize).unwrap_or(0);
    let big_input = predicted_cpu_seconds(fasta_bytes, num_threads) >= AUTO_GPU_MIN_CPU_SECONDS;
    let try_gpu = device == Device::Cuda
        || (device == Device::Auto && big_input && Gpu::has_candidate_lib());

    let (prot, n_seqs, npos, wt, trace, alphabet, muts, stats, t_read, stats_s, used_stream) =
        if !try_gpu {
            let handle = open_fasta_query(&ali_p)?;
            let prot = prot_override.unwrap_or_else(|| handle.prot.clone());
            let wt = handle.wt.clone();
            let npos = wt.len();

            let jet_p = jet_res_path.unwrap_or_else(|| out_dir.join(format!("{}_jet.res", prot)));
            let trace = read_jet_trace(&jet_p)?;
            let alphabet = load_alphabet(&alphabet_spec)?;
            let muts = match &mut_file {
                Some(mp) => Some(read_mutations(mp, npos)?),
                None => None,
            };
            let t2 = trace_squared_len(npos, &trace)?;

            let simd = CpuSimd::detect();
            if verbose {
                eprintln!(
                    "gemme-fast: device cpu ({}, {} threads, streaming)",
                    simd.name(),
                    num_threads
                );
            }
            let t_stats = Instant::now();
            let (n_seqs, stats) = stream_fasta_column_stats_cpu(handle, &t2, num_threads, simd)?;
            let stats_s = t_stats.elapsed().as_secs_f64();
            (
                prot,
                n_seqs,
                npos,
                wt,
                trace,
                alphabet,
                muts,
                stats,
                0.0,
                stats_s,
                true,
            )
        } else {
            let gpu_init = std::thread::spawn(move || {
                let t = Instant::now();
                Gpu::load(gpu_id).map(|g| (g, t.elapsed().as_secs_f64()))
            });
            let ali = read_fasta_alignment(&ali_p)?;
            let t_read = t_start.elapsed().as_secs_f64();
            let prot = prot_override.unwrap_or_else(|| ali.prot.clone());

            let jet_p = jet_res_path.unwrap_or_else(|| out_dir.join(format!("{}_jet.res", prot)));
            let trace = read_jet_trace(&jet_p)?;
            let alphabet = load_alphabet(&alphabet_spec)?;
            let muts = match &mut_file {
                Some(mp) => Some(read_mutations(mp, ali.npos)?),
                None => None,
            };

            let t2 = trace_squared(&ali, &trace)?;
            let gpu = match gpu_init
                .join()
                .map_err(|_| "CUDA init thread panicked".to_string())?
            {
                Ok(g) => Some(g),
                Err(e) if device == Device::Cuda => {
                    return Err(format!("--device cuda: no usable CUDA backend: {}", e));
                }
                Err(e) => {
                    if verbose {
                        eprintln!("gemme-fast: CUDA unavailable, using CPU ({})", e);
                    }
                    None
                }
            };
            let t_stats = Instant::now();
            let mut stats = None;
            if let Some((g, init_s)) = gpu.as_ref() {
                match g.column_stats(&ali, &t2) {
                    Ok((st, kernel_ms)) => {
                        if verbose {
                            eprintln!(
                                "gemme-fast: device cuda ({}, {} SMs, {}) init {:.3}s kernels {:.3}ms, device buffers {:.1} MiB",
                                g.name,
                                g.sm_count,
                                g.lib,
                                init_s,
                                kernel_ms,
                                g.last_device_bytes() as f64 / 1048576.0
                            );
                        }
                        stats = Some(st);
                    }
                    Err(e) if device == Device::Cuda => {
                        return Err(format!("CUDA column statistics failed: {}", e));
                    }
                    Err(e) => {
                        if verbose {
                            eprintln!("gemme-fast: CUDA failed ({}), falling back to CPU", e);
                        }
                    }
                }
            }
            let stats = match stats {
                Some(st) => st,
                None => {
                    let simd = CpuSimd::detect();
                    if verbose {
                        eprintln!(
                            "gemme-fast: device cpu ({}, {} threads)",
                            simd.name(),
                            num_threads
                        );
                    }
                    column_stats_cpu(&ali, &t2, num_threads, simd)
                }
            };
            let stats_s = t_stats.elapsed().as_secs_f64();
            drop(gpu);
            (
                prot,
                ali.n_seqs,
                ali.npos,
                ali.wt,
                trace,
                alphabet,
                muts,
                stats,
                t_read,
                stats_s,
                false,
            )
        };

    let res = finish_gemme_wt(
        n_seqs,
        &wt,
        &trace,
        &stats,
        muts.as_deref(),
        alpha,
        &alphabet,
        thresh,
    )?;

    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create output dir {}: {}", out_dir.display(), e))?;

    write_outputs(&out_dir, &prot, &res, muts.as_deref(), write_aux, num_threads)?;

    if verbose {
        if used_stream {
            eprintln!(
                "gemme-fast: {} seqs x {} cols; stream+stats {:.3}s, total {:.3}s",
                n_seqs,
                npos,
                stats_s,
                t_start.elapsed().as_secs_f64()
            );
        } else {
            eprintln!(
                "gemme-fast: {} seqs x {} cols; read {:.3}s, column stats {:.3}s, total {:.3}s",
                n_seqs,
                npos,
                t_read,
                stats_s,
                t_start.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

fn load_alphabet(alphabet_spec: &str) -> Result<ReducedAlphabet, String> {
    if alphabet_spec == "lz-bl.7" {
        Ok(ReducedAlphabet::lz_bl_7())
    } else {
        let p = Path::new(alphabet_spec);
        if p.exists() {
            ReducedAlphabet::from_file(p)
        } else if let Ok(gpath) = env::var("GEMME_PATH") {
            let candidate = Path::new(&gpath)
                .join("alphabets")
                .join(format!("{}.txt", alphabet_spec));
            ReducedAlphabet::from_file(&candidate)
        } else {
            Err(format!("alphabet '{}' not found", alphabet_spec))
        }
    }
}

fn write_outputs(
    out_dir: &Path,
    prot: &str,
    res: &gemme_fast::engine::GemmeResult,
    muts: Option<&[gemme_fast::io::MutationSpec]>,
    write_aux: bool,
    num_threads: usize,
) -> Result<(), String> {
    let mut matrix_jobs: Vec<(PathBuf, &[f64])> = Vec::with_capacity(8);
    if write_aux {
        if res.pssm_all.valid {
            matrix_jobs.push((
                out_dir.join(format!("{}_pssm.txt", prot)),
                &res.pssm_all.pssm,
            ));
        }
        if res.pssm_60.valid {
            matrix_jobs.push((
                out_dir.join(format!("{}_pssm60.txt", prot)),
                &res.pssm_60.pssm,
            ));
        }
        if res.pssm_80.valid {
            matrix_jobs.push((
                out_dir.join(format!("{}_pssm80.txt", prot)),
                &res.pssm_80.pssm,
            ));
        }
        matrix_jobs.push((
            out_dir.join(format!("{}_pred_evolInd.txt", prot)),
            &res.pred_ind,
        ));
        matrix_jobs.push((
            out_dir.join(format!("{}_pred_evolEpi.txt", prot)),
            &res.evol_dist,
        ));
    }
    if muts.is_none() {
        matrix_jobs.push((
            out_dir.join(format!("{}_normPred_evolInd.txt", prot)),
            res.norm_pred_ind_mat.as_ref().unwrap(),
        ));
        matrix_jobs.push((
            out_dir.join(format!("{}_normPred_evolEpi.txt", prot)),
            res.norm_pred_epi_mat.as_ref().unwrap(),
        ));
        matrix_jobs.push((
            out_dir.join(format!("{}_normPred_evolCombi.txt", prot)),
            res.norm_pred_combi_mat.as_ref().unwrap(),
        ));
    }

    if num_threads >= 2 && res.npos >= 256 && matrix_jobs.len() >= 2 {
        let npos = res.npos;
        let cons_path = out_dir.join(format!("{}_conservation.txt", prot));
        let cons_rows: Vec<(&str, &[f64])> = if write_aux {
            vec![
                ("trace", &res.trace),
                ("KL", &res.pssm_all.kl),
                ("SE", &res.pssm_all.se),
                ("gap", &res.gap_frac),
                ("KL60", &res.pssm_60.kl),
                ("SE60", &res.pssm_60.se),
                ("KL80", &res.pssm_80.kl),
                ("SE80", &res.pssm_80.se),
            ]
        } else {
            Vec::new()
        };
        let results: Vec<Result<(), String>> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(matrix_jobs.len() + 1);
            for (path, mat) in &matrix_jobs {
                handles.push(sc.spawn(move || write_matrix_20x_npos(path, mat, npos)));
            }
            if write_aux {
                let cons_p = &cons_path;
                let rows_ref = &cons_rows;
                handles.push(sc.spawn(move || write_conservation_table(cons_p, rows_ref, npos)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in results {
            r?;
        }
    } else {
        for (path, mat) in &matrix_jobs {
            write_matrix_20x_npos(path, mat, res.npos)?;
        }
        if write_aux {
            let cons_rows: Vec<(&str, &[f64])> = vec![
                ("trace", &res.trace),
                ("KL", &res.pssm_all.kl),
                ("SE", &res.pssm_all.se),
                ("gap", &res.gap_frac),
                ("KL60", &res.pssm_60.kl),
                ("SE60", &res.pssm_60.se),
                ("KL80", &res.pssm_80.kl),
                ("SE80", &res.pssm_80.se),
            ];
            write_conservation_table(
                &out_dir.join(format!("{}_conservation.txt", prot)),
                &cons_rows,
                res.npos,
            )?;
        }
    }

    if let Some(specs) = muts {
        write_named_vector(
            &out_dir.join(format!("{}_normPred_evolInd.txt", prot)),
            specs,
            res.norm_pred_ind_vec.as_ref().unwrap(),
        )?;
        write_named_vector(
            &out_dir.join(format!("{}_normPred_evolEpi.txt", prot)),
            specs,
            res.norm_pred_epi_vec.as_ref().unwrap(),
        )?;
        write_named_vector(
            &out_dir.join(format!("{}_normPred_evolCombi.txt", prot)),
            specs,
            res.norm_pred_combi_vec.as_ref().unwrap(),
        )?;
    }

    Ok(())
}
