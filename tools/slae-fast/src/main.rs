use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use crossbeam_channel::bounded;
use rayon::prelude::*;
use slae_fast::cpu_engine::{cpu_caps, CpuBackend, CpuEncoder, CpuPrecision};
use slae_fast::cuda_engine::{
    CudaEngine, SLAE_PREC_BF16, SLAE_PREC_FP16, SLAE_PREC_FP32, SLAE_PREC_FP8, SLAE_PREC_TF32,
};
use slae_fast::graph::{build_radius_graph, CsrGraph, DEFAULT_MAX_NUM_NEIGHBORS};
use slae_fast::output::{write_outputs, EncodedProtein, OutDtype, OutputFormat, OutputMode};
use slae_fast::pdb::{parse_structure_file, ParsedStructure};
use slae_fast::weights::{Codebook, SlaeWeights};
use slae_fast::{collect_input_files, finalize_encoded_protein, EncodeOptions};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "slae-fast", about = "Pure Rust + C + CUDA SLAE protein structure encoder")]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum DeviceArg {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Copy, ValueEnum)]
enum PrecisionArg {
    Auto,
    Bf16,
    Fp16,
    Fp32,
    Tf32,
    Fp8,
}

#[derive(Clone, Copy, ValueEnum)]
enum CpuBackendArg {
    Auto,
    Amx,
    Avx512bf16,
    Blas,
    Simd,
    Rust,
}

#[derive(Clone, Copy, ValueEnum)]
enum OutputModeArg {
    Continuous,
    Discrete,
    Both,
}

#[derive(Clone, Copy, ValueEnum)]
enum FormatArg {
    Npy,
    Mmap,
    Jsonl,
    Tsv,
}

#[derive(Clone, Copy, ValueEnum)]
enum OutDtypeArg {
    Fp32,
    Bf16,
    Fp16,
}

#[derive(Clone, Copy, ValueEnum)]
enum GraphPoolArg {
    Residue,
    Atom,
}

#[derive(Subcommand)]
enum Commands {
    /// Encode PDB/mmCIF structures into continuous embeddings and/or discrete tokens.
    Encode {
        /// Input PDB/mmCIF files or directories.
        inputs: Vec<PathBuf>,
        /// File containing one structure path per line.
        #[arg(long)]
        list: Option<PathBuf>,
        /// Stage directory with panel.jsonl + structures/<id>.pdb.
        #[arg(long)]
        stage_dir: Option<PathBuf>,
        /// Exported .slae weights file (or SLAE_FAST_WEIGHTS env var).
        #[arg(long, env = "SLAE_FAST_WEIGHTS")]
        weights: Option<PathBuf>,
        /// Radius graph cutoff in Angstroms (checkpoint r_max=8.0 is used for radial basis).
        #[arg(long, default_value_t = 6.0)]
        radius: f32,
        /// Compute device.
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        /// Compute precision.
        #[arg(long, value_enum, default_value_t = PrecisionArg::Auto)]
        precision: PrecisionArg,
        /// CPU GEMM backend.
        #[arg(long, value_enum, default_value_t = CpuBackendArg::Auto)]
        cpu_backend: CpuBackendArg,
        /// Number of CPU threads (0 = auto).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// CUDA GPU index.
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        /// Output mode (defaults to 'both' if --codebook is provided, else 'continuous').
        #[arg(long, value_enum)]
        output_mode: Option<OutputModeArg>,
        /// Codebook directory (e.g. slae_code64) or standalone centroids .npy (e.g. slae_k512_v1.npy).
        #[arg(long, env = "SLAE_FAST_CODEBOOK")]
        codebook: Option<PathBuf>,
        /// Optional minimum pLDDT threshold for discrete masking (e.g. 70.0 for AFDB/ESMFold).
        #[arg(long)]
        min_plddt: Option<f32>,
        /// Comma-separated continuous output levels: atom,residue,protein.
        #[arg(long, default_value = "residue,protein")]
        levels: String,
        /// Output dtype for continuous embeddings on disk (fp32, bf16, fp16).
        #[arg(long, value_enum, default_value_t = OutDtypeArg::Fp32)]
        out_dtype: OutDtypeArg,
        /// Protein-level pooling mode.
        #[arg(long, value_enum, default_value_t = GraphPoolArg::Residue)]
        graph_pooling: GraphPoolArg,
        /// Output format.
        #[arg(long, value_enum, default_value_t = FormatArg::Npy)]
        format: FormatArg,
        /// Output file or directory path.
        #[arg(long, short = 'o')]
        out: PathBuf,
        /// Limit number of input structures (0 = all).
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Print per-stage timing summary to stderr.
        #[arg(long)]
        verbose: bool,
    },
    /// Benchmark throughput on a set of PDB/mmCIF files without writing output files.
    Bench {
        inputs: Vec<PathBuf>,
        #[arg(long, env = "SLAE_FAST_WEIGHTS")]
        weights: Option<PathBuf>,
        #[arg(long, default_value_t = 6.0)]
        radius: f32,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, value_enum, default_value_t = PrecisionArg::Auto)]
        precision: PrecisionArg,
        #[arg(long, value_enum, default_value_t = CpuBackendArg::Auto)]
        cpu_backend: CpuBackendArg,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        #[arg(long, env = "SLAE_FAST_CODEBOOK")]
        codebook: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        repeats: usize,
        #[arg(long, default_value_t = 0)]
        limit: usize,
    },
    /// Print CPU ISA capabilities and weights metadata.
    Info {
        #[arg(long, env = "SLAE_FAST_WEIGHTS")]
        weights: Option<PathBuf>,
    },
}

fn resolve_weights_path(arg: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = arg {
        return Ok(p);
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("autoencoder.slae"));
            candidates.push(dir.join("weights").join("autoencoder.slae"));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("weights").join("autoencoder.slae"));
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(
            PathBuf::from(&home)
                .join(".cache/fastbio/slae-fast/autoencoder.slae"),
        );
        candidates.push(
            PathBuf::from(&home)
                .join(".local/share/fastbio/slae-fast/weights/autoencoder.slae"),
        );
    }
    for p in &candidates {
        if p.is_file() {
            return Ok(p.clone());
        }
    }
    bail!("--weights not specified and default autoencoder.slae not found (set SLAE_FAST_WEIGHTS or run tools/export_weights.py)")
}

fn configure_threads(threads: usize) {
    let n = if threads > 0 {
        threads
    } else if let Ok(s) = std::env::var("SLURM_CPUS_PER_TASK") {
        s.parse::<usize>().unwrap_or(0)
    } else {
        0
    };
    if n > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
    }
}

fn to_cpu_backend(b: CpuBackendArg) -> CpuBackend {
    match b {
        CpuBackendArg::Auto => CpuBackend::Auto,
        CpuBackendArg::Amx => CpuBackend::Amx,
        CpuBackendArg::Avx512bf16 => CpuBackend::Avx512Bf16,
        CpuBackendArg::Blas => CpuBackend::Blas,
        CpuBackendArg::Simd => CpuBackend::Simd,
        CpuBackendArg::Rust => CpuBackend::Rust,
    }
}

fn to_cpu_prec(p: PrecisionArg) -> CpuPrecision {
    match p {
        PrecisionArg::Auto => CpuPrecision::Auto,
        PrecisionArg::Bf16 | PrecisionArg::Fp8 => CpuPrecision::Bf16,
        PrecisionArg::Fp16 | PrecisionArg::Fp32 | PrecisionArg::Tf32 => CpuPrecision::Fp32,
    }
}

fn to_cuda_prec(p: PrecisionArg) -> i32 {
    match p {
        PrecisionArg::Auto | PrecisionArg::Fp16 => SLAE_PREC_FP16,
        PrecisionArg::Bf16 => SLAE_PREC_BF16,
        PrecisionArg::Fp32 => SLAE_PREC_FP32,
        PrecisionArg::Tf32 => SLAE_PREC_TF32,
        PrecisionArg::Fp8 => SLAE_PREC_FP8,
    }
}

enum ActiveEngine<'a> {
    Cuda(CudaEngine, &'a SlaeWeights),
    Cpu(CpuEncoder<'a>),
}

fn init_engine<'a>(
    weights: &'a SlaeWeights,
    device: DeviceArg,
    precision: PrecisionArg,
    cpu_backend: CpuBackendArg,
    gpu: i32,
) -> Result<ActiveEngine<'a>> {
    let cuda_opt = match device {
        DeviceArg::Cpu => None,
        DeviceArg::Cuda => Some(CudaEngine::new(weights, gpu, to_cuda_prec(precision))?),
        DeviceArg::Auto => CudaEngine::new(weights, gpu, to_cuda_prec(precision)).ok(),
    };
    if let Some(cuda) = cuda_opt {
        Ok(ActiveEngine::Cuda(cuda, weights))
    } else {
        Ok(ActiveEngine::Cpu(CpuEncoder::new(
            weights,
            to_cpu_backend(cpu_backend),
            to_cpu_prec(precision),
        )))
    }
}

fn run_pipeline_with_engine(
    files: &[(String, PathBuf)],
    engine: &mut ActiveEngine<'_>,
    codebook: Option<&Codebook>,
    opts: &EncodeOptions,
) -> Result<(Vec<EncodedProtein>, String, f64, f64, usize)> {
    let t_start = Instant::now();
    match engine {
        ActiveEngine::Cuda(cuda, weights) => {
            let backend_name = format!(
                "cuda:{}:{} (vram={:.0}MB)",
                cuda.device_name,
                match cuda.precision {
                    SLAE_PREC_FP32 => "fp32",
                    SLAE_PREC_TF32 => "tf32",
                    SLAE_PREC_FP8 => "fp8",
                    SLAE_PREC_FP16 => "fp16",
                    _ => "bf16",
                },
                cuda.vram_bytes as f64 / 1e6
            );
            // 3-stage overlapped pipeline:
            //   Stage 1 (producer thread): parallel parse + radius graph
            //   Stage 2 (main thread):     CUDA pack + double-buffered GPU execution
            //   Stage 3 (consumer thread): residue/protein pooling + codebook quantization
            let batch_size = 12usize;
            let (tx_in, rx_in) = bounded::<Vec<(usize, Result<(ParsedStructure, CsrGraph)>)>>(4);
            let (tx_post, rx_post) =
                bounded::<(Vec<usize>, Vec<(ParsedStructure, CsrGraph)>, Vec<Vec<f32>>)>(4);
            let radius = opts.radius;

            let n_files = files.len();
            let mut n_failed = 0usize;
            let mut gpu_secs = 0.0f64;
            let mut post_drain_secs = 0.0f64;

            let results: Vec<Option<EncodedProtein>> = std::thread::scope(|scope| -> Result<Vec<Option<EncodedProtein>>> {
                scope.spawn(move || {
                    for (chunk_idx, chunk) in files.chunks(batch_size).enumerate() {
                        let base = chunk_idx * batch_size;
                        let parsed: Vec<(usize, Result<(ParsedStructure, CsrGraph)>)> = chunk
                            .par_iter()
                            .enumerate()
                            .map(|(i, (id, path))| {
                                let res = parse_structure_file(path, Some(id.clone())).and_then(|st| {
                                    let g = build_radius_graph(&st.pos, radius, DEFAULT_MAX_NUM_NEIGHBORS)?;
                                    Ok((st, g))
                                });
                                (base + i, res)
                            })
                            .collect();
                        if tx_in.send(parsed).is_err() {
                            break;
                        }
                    }
                });

                let post_handle = scope.spawn(move || {
                    let mut out: Vec<Option<EncodedProtein>> = (0..n_files).map(|_| None).collect();
                    for (ok_indices, ok_data, atom_embs) in rx_post {
                        for ((idx, (st, g)), atom_emb) in ok_indices
                            .into_iter()
                            .zip(ok_data.into_iter())
                            .zip(atom_embs.into_iter())
                        {
                            out[idx] = Some(finalize_encoded_protein(
                                st,
                                g.avg_neighbors,
                                atom_emb,
                                codebook,
                                opts,
                            ));
                        }
                    }
                    out
                });

                for batch in rx_in {
                    let mut ok_indices = Vec::with_capacity(batch.len());
                    let mut ok_data: Vec<(ParsedStructure, CsrGraph)> = Vec::with_capacity(batch.len());
                    for (idx, item) in batch {
                        match item {
                            Ok(pair) => {
                                ok_indices.push(idx);
                                ok_data.push(pair);
                            }
                            Err(e) => {
                                n_failed += 1;
                                eprintln!("WARN failed {}: {e}", files[idx].1.display());
                            }
                        }
                    }
                    if ok_data.is_empty() {
                        continue;
                    }
                    let refs: Vec<(&ParsedStructure, &CsrGraph)> =
                        ok_data.iter().map(|(s, g)| (s, g)).collect();
                    let tg = Instant::now();
                    let atom_embs = cuda.pack_and_encode_batch(weights, &refs)?;
                    gpu_secs += tg.elapsed().as_secs_f64();

                    if tx_post.send((ok_indices, ok_data, atom_embs)).is_err() {
                        break;
                    }
                }
                drop(tx_post);
                let td = Instant::now();
                let out = post_handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("post-processing thread panicked"))?;
                post_drain_secs = td.elapsed().as_secs_f64();
                Ok(out)
            })?;

            let final_out: Vec<EncodedProtein> = results.into_iter().flatten().collect();
            let total_secs = t_start.elapsed().as_secs_f64();
            let parse_wait_s = (total_secs - gpu_secs - post_drain_secs).max(0.0);
            let backend_name = format!(
                "{backend_name} [parse_wait={parse_wait_s:.3}s gpu={gpu_secs:.3}s post_drain={post_drain_secs:.3}s]"
            );
            Ok((final_out, backend_name, total_secs, gpu_secs, n_failed))
        }
        ActiveEngine::Cpu(cpu) => {
            let backend_name = format!("{} (threads={})", cpu.mode_name(), rayon::current_num_threads());
        let radius = opts.radius;

        // Parse & build graphs in parallel, then encode (each structure parallelizes across atom tiles too!)
        let encoded: Vec<Result<EncodedProtein>> = files
            .par_iter()
            .map(|(id, path)| {
                let st = parse_structure_file(path, Some(id.clone()))?;
                let g = build_radius_graph(&st.pos, radius, DEFAULT_MAX_NUM_NEIGHBORS)?;
                let atom_emb = cpu.encode_atoms(&st, &g);
                Ok(finalize_encoded_protein(st, g.avg_neighbors, atom_emb, codebook, opts))
            })
            .collect();

        let mut final_out = Vec::with_capacity(encoded.len());
        let mut n_failed = 0usize;
        for (i, r) in encoded.into_iter().enumerate() {
            match r {
                Ok(e) => final_out.push(e),
                Err(err) => {
                    n_failed += 1;
                    eprintln!("WARN failed {}: {err}", files[i].1.display());
                }
            }
        }
        let total_secs = t_start.elapsed().as_secs_f64();
        Ok((final_out, backend_name, total_secs, total_secs, n_failed))
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Info { weights } => {
            let caps = cpu_caps();
            println!(
                "CPU caps: amx_bf16={} avx512_bf16={} avx512f={} avx2={} openblas={}",
                (caps & 1) != 0,
                (caps & 2) != 0,
                (caps & 4) != 0,
                (caps & 8) != 0,
                (caps & 16) != 0
            );
            if let Some(wp) = weights {
                let w = SlaeWeights::load(&wp)?;
                println!(
                    "Weights: {} r_max={} poly_p={} cutoffs={:?} w3j0_nnz={} ckpt_sha256={}",
                    wp.display(),
                    w.r_max,
                    w.poly_p,
                    w.per_layer_cutoffs,
                    w.w3j0.len(),
                    &w.ckpt_sha256_hex()[..16]
                );
            }
        }
        Commands::Encode {
            inputs,
            list,
            stage_dir,
            weights,
            radius,
            device,
            precision,
            cpu_backend,
            threads,
            gpu,
            output_mode,
            codebook,
            min_plddt,
            levels,
            out_dtype,
            graph_pooling,
            format,
            out,
            limit,
            verbose,
        } => {
            configure_threads(threads);
            let t0 = Instant::now();
            let wpath = resolve_weights_path(weights)?;
            let w = SlaeWeights::load(&wpath)?;
            let cb = match &codebook {
                Some(p) => Some(Codebook::load(p)?),
                None => None,
            };
            let mode = match output_mode {
                Some(OutputModeArg::Continuous) => OutputMode::Continuous,
                Some(OutputModeArg::Discrete) => OutputMode::Discrete,
                Some(OutputModeArg::Both) => OutputMode::Both,
                None => {
                    if cb.is_some() {
                        OutputMode::Both
                    } else {
                        OutputMode::Continuous
                    }
                }
            };
            if matches!(mode, OutputMode::Discrete | OutputMode::Both) && cb.is_none() {
                bail!("--output-mode discrete/both requires --codebook <path>");
            }

            let mut files = collect_input_files(&inputs, list.as_deref(), stage_dir.as_deref())?;
            if limit > 0 && files.len() > limit {
                files.truncate(limit);
            }
            if files.is_empty() {
                bail!("no input PDB/mmCIF files found");
            }

            let level_set: Vec<&str> = levels.split(',').map(|s| s.trim()).collect();
            let want_cont = !matches!(mode, OutputMode::Discrete);
            let opts = EncodeOptions {
                radius,
                want_atoms: want_cont && level_set.contains(&"atom"),
                want_residues: want_cont && level_set.contains(&"residue"),
                want_protein: want_cont && level_set.contains(&"protein"),
                atom_level_graph_pool: matches!(graph_pooling, GraphPoolArg::Atom),
                min_plddt,
            };

            let load_s = t0.elapsed().as_secs_f64();
            let mut engine = init_engine(&w, device, precision, cpu_backend, gpu)?;
            let (results, backend_name, encode_s, compute_s, n_failed) = run_pipeline_with_engine(
                &files,
                &mut engine,
                cb.as_ref(),
                &opts,
            )?;

            let tw = Instant::now();
            let fmt = match format {
                FormatArg::Npy => OutputFormat::Npy,
                FormatArg::Mmap => OutputFormat::Mmap,
                FormatArg::Jsonl => OutputFormat::Jsonl,
                FormatArg::Tsv => OutputFormat::Tsv,
            };
            let odt = match out_dtype {
                OutDtypeArg::Fp32 => OutDtype::Fp32,
                OutDtypeArg::Bf16 => OutDtype::Bf16,
                OutDtypeArg::Fp16 => OutDtype::Fp16,
            };
            write_outputs(&out, fmt, mode, odt, cb.as_ref().map(|c| c.k), &results)?;
            let write_s = tw.elapsed().as_secs_f64();

            let total_res: usize = results.iter().map(|r| r.n_residues).sum();
            let total_atoms: usize = results.iter().map(|r| r.n_atoms).sum();
            let summary = serde_json::json!({
                "backend": backend_name,
                "output_mode": match mode {
                    OutputMode::Continuous => "continuous",
                    OutputMode::Discrete => "discrete",
                    OutputMode::Both => "both",
                },
                "out_dtype": if want_cont { Some(odt.name()) } else { None },
                "n_ok": results.len(),
                "n_failed": n_failed,
                "n_residues": total_res,
                "n_atoms": total_atoms,
                "radius": radius,
                "load_s": load_s,
                "encode_s": encode_s,
                "compute_s": compute_s,
                "write_s": write_s,
                "proteins_per_sec": results.len() as f64 / encode_s.max(1e-9),
                "residues_per_sec": total_res as f64 / encode_s.max(1e-9),
            });
            if verbose {
                eprintln!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!("{}", serde_json::to_string(&summary)?);
            }
        }
        Commands::Bench {
            inputs,
            weights,
            radius,
            device,
            precision,
            cpu_backend,
            threads,
            gpu,
            codebook,
            repeats,
            limit,
        } => {
            configure_threads(threads);
            let wpath = resolve_weights_path(weights)?;
            let w = SlaeWeights::load(&wpath)?;
            let cb = match &codebook {
                Some(p) => Some(Codebook::load(p)?),
                None => None,
            };
            let mut files = collect_input_files(&inputs, None, None)?;
            if limit > 0 && files.len() > limit {
                files.truncate(limit);
            }
            if files.is_empty() {
                bail!("no input files for bench");
            }
            let opts = EncodeOptions {
                radius,
                ..Default::default()
            };

            let mut engine = init_engine(&w, device, precision, cpu_backend, gpu)?;
            let mut times = Vec::with_capacity(repeats);
            let mut last_summary = serde_json::Value::Null;
            for r in 0..repeats {
                let (results, backend_name, encode_s, compute_s, n_failed) = run_pipeline_with_engine(
                    &files,
                    &mut engine,
                    cb.as_ref(),
                    &opts,
                )?;
                let total_res: usize = results.iter().map(|x| x.n_residues).sum();
                let total_atoms: usize = results.iter().map(|x| x.n_atoms).sum();
                let total_edges: f64 = results
                    .iter()
                    .map(|x| x.n_atoms as f64 * x.avg_neighbors as f64)
                    .sum();
                times.push(encode_s);
                eprintln!(
                    "repeat {}/{}: backend={} ok={} failed={} res={} edges={:.0} encode_s={:.4} compute_s={:.4} prot/s={:.1} res/s={:.0}",
                    r + 1,
                    repeats,
                    backend_name,
                    results.len(),
                    n_failed,
                    total_res,
                    total_edges,
                    encode_s,
                    compute_s,
                    results.len() as f64 / encode_s.max(1e-9),
                    total_res as f64 / encode_s.max(1e-9),
                );
                last_summary = serde_json::json!({
                    "backend": backend_name,
                    "n_ok": results.len(),
                    "n_failed": n_failed,
                    "n_residues": total_res,
                    "n_atoms": total_atoms,
                    "n_edges": total_edges as u64,
                });
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let med = times[times.len() / 2];
            let min = times[0];
            let max = *times.last().unwrap();
            let n_ok = last_summary["n_ok"].as_u64().unwrap_or(0) as f64;
            let n_res = last_summary["n_residues"].as_u64().unwrap_or(0) as f64;
            let out = serde_json::json!({
                "backend": last_summary["backend"],
                "repeats": repeats,
                "n_ok": n_ok as u64,
                "n_failed": last_summary["n_failed"],
                "n_residues": n_res as u64,
                "n_edges": last_summary["n_edges"],
                "median_s": med,
                "min_s": min,
                "max_s": max,
                "median_prot_per_s": n_ok / med.max(1e-9),
                "median_res_per_s": n_res / med.max(1e-9),
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
    }
    Ok(())
}
