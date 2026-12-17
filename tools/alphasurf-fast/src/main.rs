//! `alphasurf-fast` CLI: high-throughput pure Rust + C + CUDA AlphaSurf surface encoder.

use alphasurf_fast::cpu_engine::{cpu_caps, cpu_caps_string};
use alphasurf_fast::output::{
    write_alphasurf_npz, write_jsonl, write_mmap_codes, write_npy_dir, OutDtype, OutputFormat,
    OutputMode,
};
use alphasurf_fast::pdb::LoadOptions;
use alphasurf_fast::weights::{AlphaSurfWeights, Codebook};
use alphasurf_fast::{AlphaSurfEngine, DeviceMode, EncodeConfig, PrecisionMode};
use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "alphasurf-fast",
    version,
    about = "Pure Rust + C + CUDA AlphaSurf protein surface encoder (continuous FP32/BF16/FP16 & discrete code64/k512)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliDevice {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliPrecision {
    Auto,
    Fp16,
    Bf16,
    Tf32,
    Fp32,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliOutputMode {
    Continuous,
    Discrete,
    Both,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliOutDtype {
    Fp32,
    Bf16,
    Fp16,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliFormat {
    Npz,
    Npy,
    Mmap,
    Jsonl,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect CPU ISA capabilities, CUDA availability, and weights contract
    Info {
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "auto")]
        device: CliDevice,
        #[arg(long, value_enum, default_value = "auto")]
        precision: CliPrecision,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
    },
    /// Encode PDB / .pdb.gz / mmCIF / .cif.gz structures
    Encode {
        /// Structure files or directories
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output file (.npz / .jsonl) or directory (.npy / mmap)
        #[arg(short = 'o', long = "output", alias = "out")]
        output: PathBuf,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long)]
        codebook: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "auto")]
        device: CliDevice,
        #[arg(long, value_enum, default_value = "auto")]
        precision: CliPrecision,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        #[arg(long, value_enum, default_value = "continuous")]
        output_mode: CliOutputMode,
        #[arg(long, value_enum, default_value = "fp32")]
        out_dtype: CliOutDtype,
        /// Comma-separated levels: vertex,residue,protein
        #[arg(long, default_value = "protein")]
        levels: String,
        #[arg(long, value_enum)]
        format: Option<CliFormat>,
        #[arg(long)]
        min_plddt: Option<f32>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long, default_value_t = 64)]
        batch_size: usize,
        #[arg(long, default_value_t = false)]
        gpu_spectral: bool,
        #[arg(long, default_value_t = false, hide = true)]
        cpu_spectral: bool,
        #[arg(long, default_value_t = false)]
        include_hydrogen: bool,
        #[arg(long, default_value_t = false)]
        include_hetero: bool,
    },
    /// Benchmark end-to-end throughput on a set of structures
    Bench {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long)]
        codebook: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "auto")]
        device: CliDevice,
        #[arg(long, value_enum, default_value = "auto")]
        precision: CliPrecision,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        #[arg(long, default_value_t = 3)]
        repeats: usize,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long, default_value_t = 64)]
        batch_size: usize,
        #[arg(long, default_value_t = false)]
        gpu_spectral: bool,
        #[arg(long, default_value_t = false, hide = true)]
        cpu_spectral: bool,
    },
}

fn collect_structures(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in inputs {
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|path| is_structure_file(path))
                .collect();
            entries.sort();
            out.extend(entries);
        } else if p.exists() {
            out.push(p.clone());
        } else {
            bail!("input path does not exist: {}", p.display());
        }
    }
    if out.is_empty() {
        bail!("no structure files found in inputs");
    }
    Ok(out)
}

fn is_structure_file(p: &Path) -> bool {
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    name.ends_with(".pdb")
        || name.ends_with(".pdb.gz")
        || name.ends_with(".cif")
        || name.ends_with(".cif.gz")
        || name.ends_with(".mmcif")
        || name.ends_with(".mmcif.gz")
        || name.ends_with(".ent")
}

fn to_device(d: CliDevice) -> DeviceMode {
    match d {
        CliDevice::Auto => DeviceMode::Auto,
        CliDevice::Cuda => DeviceMode::Cuda,
        CliDevice::Cpu => DeviceMode::Cpu,
    }
}

fn to_prec(p: CliPrecision) -> PrecisionMode {
    match p {
        CliPrecision::Auto => PrecisionMode::Auto,
        CliPrecision::Fp16 => PrecisionMode::Fp16,
        CliPrecision::Bf16 => PrecisionMode::Bf16,
        CliPrecision::Tf32 => PrecisionMode::Tf32,
        CliPrecision::Fp32 => PrecisionMode::Fp32,
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Info {
            weights,
            device,
            precision,
            device_id,
        } => {
            let caps = cpu_caps();
            let wpath = AlphaSurfWeights::resolve_default_path(weights.as_deref())?;
            let w = AlphaSurfWeights::load(&wpath)?;
            let engine =
                AlphaSurfEngine::new(Some(&wpath), to_device(device), to_prec(precision), device_id)?;
            let info = serde_json::json!({
                "alphasurf_fast_version": env!("CARGO_PKG_VERSION"),
                "backend": engine.backend_label,
                "is_cuda": engine.is_cuda,
                "cpu_isa": cpu_caps_string(caps),
                "weights_path": w.source_path,
                "checkpoint_sha256": w.ckpt_sha256_hex(),
                "dim": w.dim,
                "depth": w.depth,
                "eigenvectors": w.eigenvectors,
                "output_dim": w.output_dim,
                "default_code64_codebook": Codebook::resolve_default_code64(),
            });
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
        Commands::Encode {
            inputs,
            output,
            weights,
            codebook,
            device,
            precision,
            device_id,
            output_mode,
            out_dtype,
            levels,
            format,
            min_plddt,
            threads,
            batch_size,
            gpu_spectral,
            cpu_spectral,
            include_hydrogen,
            include_hetero,
        } => {
            if let Some(t) = threads {
                let _ = rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build_global();
            }
            let files = collect_structures(&inputs)?;
            let engine = AlphaSurfEngine::new(
                weights.as_deref(),
                to_device(device),
                to_prec(precision),
                device_id,
            )?;

            let omode = match output_mode {
                CliOutputMode::Continuous => OutputMode::Continuous,
                CliOutputMode::Discrete => OutputMode::Discrete,
                CliOutputMode::Both => OutputMode::Both,
            };
            let odtype = match out_dtype {
                CliOutDtype::Fp32 => OutDtype::Fp32,
                CliOutDtype::Bf16 => OutDtype::Bf16,
                CliOutDtype::Fp16 => OutDtype::Fp16,
            };
            let fmt = match format {
                Some(CliFormat::Npz) => OutputFormat::Npz,
                Some(CliFormat::Npy) => OutputFormat::Npy,
                Some(CliFormat::Mmap) => OutputFormat::Mmap,
                Some(CliFormat::Jsonl) => OutputFormat::Jsonl,
                None => {
                    let ext = output
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if ext == "npz" {
                        OutputFormat::Npz
                    } else if ext == "jsonl" {
                        OutputFormat::Jsonl
                    } else if omode == OutputMode::Discrete {
                        OutputFormat::Mmap
                    } else {
                        OutputFormat::Npy
                    }
                }
            };

            let need_codes = matches!(omode, OutputMode::Discrete | OutputMode::Both)
                || codebook.is_some();
            let cb = if need_codes {
                let cb_path = match codebook {
                    Some(p) => p,
                    None => Codebook::resolve_default_code64().ok_or_else(|| {
                        anyhow::anyhow!(
                            "discrete mode requested but no default code64 codebook found; pass --codebook"
                        )
                    })?,
                };
                Some(Codebook::load(&cb_path)?)
            } else {
                None
            };

            let lvl_parts: Vec<&str> = levels.split(',').map(|s| s.trim()).collect();
            let save_vertex = lvl_parts.iter().any(|&s| s == "vertex" || s == "point");
            let save_residue = lvl_parts.iter().any(|&s| s == "residue");
            let save_protein = lvl_parts.iter().any(|&s| s == "protein" || s == "pooled");

            let cfg = EncodeConfig {
                need_vertex: save_vertex,
                need_residue: save_residue || need_codes,
                need_codes,
                min_plddt,
                batch_size,
                gpu_spectral: gpu_spectral && !cpu_spectral,
                load_opts: LoadOptions {
                    model: 1,
                    include_hydrogen,
                    include_hetero,
                },
            };

            let t0 = Instant::now();
            let (results, failures) = engine.encode_paths(&files, cb.as_ref(), &cfg)?;
            let elapsed = t0.elapsed().as_secs_f64();

            if results.is_empty() {
                for (p, e) in failures.iter().take(5) {
                    eprintln!("FAILED {}: {}", p.display(), e);
                }
                bail!("AlphaSurf produced no embeddings ({} failed)", failures.len());
            }

            let total_pts: usize = results.iter().map(|r| r.n_surface_points).sum();
            let total_res: usize = results.iter().map(|r| r.n_residues).sum();
            let meta = serde_json::json!({
                "alphasurf_fast_version": env!("CARGO_PKG_VERSION"),
                "backend": engine.backend_label,
                "is_cuda": engine.is_cuda,
                "checkpoint_sha256": engine.weights.ckpt_sha256_hex(),
                "n_requested": files.len(),
                "n_success": results.len(),
                "n_failed": failures.len(),
                "total_surface_points": total_pts,
                "total_residues": total_res,
                "elapsed_seconds": elapsed,
                "structures_per_second": results.len() as f64 / elapsed.max(1e-9),
                "out_dtype": odtype.name(),
                "pooling": "mean_std_min_max",
                "pooled_embedding_dim": 4 * engine.weights.output_dim,
                "point_embedding_dim": engine.weights.output_dim,
            });

            match fmt {
                OutputFormat::Npz => {
                    write_alphasurf_npz(&output, &results, odtype, Some(&meta))?;
                }
                OutputFormat::Mmap => {
                    let k = cb.as_ref().map(|c| c.k).unwrap_or(64);
                    write_mmap_codes(&output, &results, k)?;
                    fs::write(
                        output.join("summary.json"),
                        serde_json::to_string_pretty(&meta)? + "\n",
                    )?;
                }
                OutputFormat::Npy => {
                    let k = cb.as_ref().map(|c| c.k).unwrap_or(64);
                    write_npy_dir(
                        &output,
                        &results,
                        odtype,
                        save_vertex,
                        save_residue,
                        save_protein,
                        need_codes,
                        k,
                    )?;
                    fs::write(
                        output.join("summary.json"),
                        serde_json::to_string_pretty(&meta)? + "\n",
                    )?;
                }
                OutputFormat::Jsonl => {
                    write_jsonl(&output, &results)?;
                }
            }

            if !failures.is_empty() {
                eprintln!(
                    "Warning: {}/{} structures failed (first: {}: {})",
                    failures.len(),
                    files.len(),
                    failures[0].0.display(),
                    failures[0].1
                );
            }
            println!("{}", serde_json::to_string_pretty(&meta)?);
        }
        Commands::Bench {
            inputs,
            weights,
            codebook,
            device,
            precision,
            device_id,
            repeats,
            threads,
            batch_size,
            gpu_spectral,
            cpu_spectral,
        } => {
            if let Some(t) = threads {
                let _ = rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build_global();
            }
            let files = collect_structures(&inputs)?;
            let engine = AlphaSurfEngine::new(
                weights.as_deref(),
                to_device(device),
                to_prec(precision),
                device_id,
            )?;
            let cb = match codebook {
                Some(p) => Some(Codebook::load(&p)?),
                None => Codebook::resolve_default_code64()
                    .and_then(|p| Codebook::load(&p).ok()),
            };
            let cfg = EncodeConfig {
                need_vertex: false,
                need_residue: true,
                need_codes: cb.is_some(),
                min_plddt: None,
                batch_size,
                gpu_spectral: gpu_spectral && !cpu_spectral,
                load_opts: LoadOptions::default(),
            };

            // Warmup pass
            let (warm_res, warm_err) = engine.encode_paths(&files, cb.as_ref(), &cfg)?;
            let n_ok = warm_res.len();
            let total_pts: usize = warm_res.iter().map(|r| r.n_surface_points).sum();
            let total_res: usize = warm_res.iter().map(|r| r.n_residues).sum();

            let mut times = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let t0 = Instant::now();
                let _ = engine.encode_paths(&files, cb.as_ref(), &cfg)?;
                times.push(t0.elapsed().as_secs_f64());
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let median_s = times[times.len() / 2];
            let best_s = times[0];
            let out = serde_json::json!({
                "backend": engine.backend_label,
                "is_cuda": engine.is_cuda,
                "gpu_spectral": gpu_spectral && !cpu_spectral,
                "threads": rayon::current_num_threads(),
                "batch_size": batch_size,
                "n_structures": n_ok,
                "n_failed": warm_err.len(),
                "total_surface_points": total_pts,
                "total_residues": total_res,
                "repeats": repeats,
                "times_s": times,
                "median_s": median_s,
                "best_s": best_s,
                "median_struct_per_s": n_ok as f64 / median_s.max(1e-9),
                "best_struct_per_s": n_ok as f64 / best_s.max(1e-9),
                "median_ms_per_struct": (median_s * 1e3) / n_ok.max(1) as f64,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
    }
    Ok(())
}
