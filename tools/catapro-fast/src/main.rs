use anyhow::{bail, Result};
use catapro_fast::cpu_engine::{cpu_caps, format_cpu_caps, select_cpu_backend};
use catapro_fast::cuda_engine::probe_cuda;
use catapro_fast::io::{read_catapro_csv, read_sequences, write_catapro_csv, write_npy_2d, OutDtype};
use catapro_fast::maccs::compute_maccs_167;
use catapro_fast::tokenizer::{tokenize_prott5, UnigramTokenizer};
use catapro_fast::weights::{discover_asset, SubstrateCache, T5Weights};
use catapro_fast::{CataproPipeline, DevicePref, PrecisionPref, T5Backend};
use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "catapro-fast", version, about = "Pure Rust + C + CUDA ProtT5-XL-U50 + CataPro enzyme kinetics engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum DeviceArg {
    Auto,
    Cuda,
    Cpu,
}
impl From<DeviceArg> for DevicePref {
    fn from(a: DeviceArg) -> Self {
        match a {
            DeviceArg::Auto => DevicePref::Auto,
            DeviceArg::Cuda => DevicePref::Cuda,
            DeviceArg::Cpu => DevicePref::Cpu,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum PrecArg {
    Auto,
    Fp16,
    Bf16,
    Tf32,
    Fp32,
}
impl From<PrecArg> for PrecisionPref {
    fn from(a: PrecArg) -> Self {
        match a {
            PrecArg::Auto => PrecisionPref::Auto,
            PrecArg::Fp16 => PrecisionPref::Fp16,
            PrecArg::Bf16 => PrecisionPref::Bf16,
            PrecArg::Tf32 => PrecisionPref::Tf32,
            PrecArg::Fp32 => PrecisionPref::Fp32,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum OutDtypeArg {
    Fp32,
    Fp16,
    Bf16,
}
impl From<OutDtypeArg> for OutDtype {
    fn from(a: OutDtypeArg) -> Self {
        match a {
            OutDtypeArg::Fp32 => OutDtype::F32,
            OutDtypeArg::Fp16 => OutDtype::F16,
            OutDtypeArg::Bf16 => OutDtype::Bf16,
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Predict enzyme kinetics (log10 kcat, log10 Km, log10 kcat/Km) from a CataPro CSV
    Predict {
        /// Input CSV (columns: Enzyme_id,type,sequence,smiles or Sequence,Smiles)
        #[arg(short = 'i', long = "input")]
        input: PathBuf,
        /// Output CSV path
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
        /// Weights directory (auto-discovered if omitted)
        #[arg(long)]
        weights_dir: Option<PathBuf>,
        /// Explicit substrate cache (.catasub) path
        #[arg(long)]
        substrate_cache: Option<PathBuf>,
        /// Bypass substrate cache and compute MolT5 + Rust MACCS live for every SMILES
        #[arg(long)]
        no_substrate_cache: bool,
        /// Device selection: auto (GPU if visible else CPU), cuda, or cpu
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        /// Compute precision: auto (fp16 on GPU, bf16/fp32 on CPU), fp16, bf16, tf32, fp32
        #[arg(long, value_enum, default_value_t = PrecArg::Auto)]
        precision: PrecArg,
        /// CUDA device index
        #[arg(long, default_value_t = 0)]
        gpu_id: i32,
        /// Max tokens per GPU micro-batch
        #[arg(long, default_value_t = 8192)]
        max_tokens: usize,
        /// CPU thread count (default: all available)
        #[arg(long)]
        threads: Option<usize>,
        /// Disable runtime-dlopen OpenBLAS on CPU (test built-in AVX-512F/AVX2 kernels)
        #[arg(long)]
        no_openblas: bool,
    },

    /// Standalone ProtT5-XL-U50 protein encoder (FASTA/FASTA.gz/CSV -> .npy embeddings)
    Embed {
        /// Input FASTA / .fa.gz / CSV with 'sequence' column
        #[arg(short = 'i', long = "input")]
        input: PathBuf,
        /// Output .npy file (mean-pooled [N, 1024]) or directory (when --per-residue)
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
        /// Output per-residue embeddings [L, 1024] (one .npy per protein in output dir)
        #[arg(long)]
        per_residue: bool,
        /// Output dtype for .npy file
        #[arg(long, value_enum, default_value_t = OutDtypeArg::Fp32)]
        out_dtype: OutDtypeArg,
        /// Apply CataPro truncation (>1000 aa -> first 500 + last 500)
        #[arg(long)]
        catapro_truncate: bool,
        /// Optional maximum residue length truncation
        #[arg(long)]
        max_len: Option<usize>,
        #[arg(long)]
        weights_dir: Option<PathBuf>,
        #[arg(long)]
        prott5_weights: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, value_enum, default_value_t = PrecArg::Auto)]
        precision: PrecArg,
        #[arg(long, default_value_t = 0)]
        gpu_id: i32,
        #[arg(long, default_value_t = 8192)]
        max_tokens: usize,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        no_openblas: bool,
    },

    /// Precompute a custom .catasub substrate cache from SMILES in a CSV or line-per-SMILES file
    CacheSubstrates {
        #[arg(short = 'i', long = "input")]
        input: PathBuf,
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
        #[arg(long)]
        weights_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, value_enum, default_value_t = PrecArg::Auto)]
        precision: PrecArg,
        #[arg(long, default_value_t = 0)]
        gpu_id: i32,
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Benchmark end-to-end CataPro inference (warmup + repeats)
    Bench {
        #[arg(short = 'i', long = "input")]
        input: PathBuf,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = 5)]
        repeats: usize,
        #[arg(long)]
        weights_dir: Option<PathBuf>,
        #[arg(long)]
        no_substrate_cache: bool,
        #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        #[arg(long, value_enum, default_value_t = PrecArg::Auto)]
        precision: PrecArg,
        #[arg(long, default_value_t = 0)]
        gpu_id: i32,
        #[arg(long, default_value_t = 8192)]
        max_tokens: usize,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        no_openblas: bool,
    },

    /// Inspect detected CPU ISAs, CUDA availability, and binary weight headers
    Info {
        #[arg(long)]
        weights_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        gpu_id: i32,
    },
}

fn configure_threads(threads: Option<usize>) {
    if let Some(t) = threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t.max(1)).build_global();
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info { weights_dir, gpu_id } => {
            let caps = cpu_caps();
            println!("catapro-fast {}", env!("CARGO_PKG_VERSION"));
            println!("CPU capabilities : {}", format_cpu_caps(caps));
            println!("CPU default      : {}", select_cpu_backend(false, false).label());
            println!("CPU FP32         : {}", select_cpu_backend(true, false).label());
            match probe_cuda(gpu_id) {
                Some((cnt, name, sm)) => println!("CUDA             : available ({cnt} device(s), gpu {gpu_id} = {name}, sm_{sm})"),
                None => println!("CUDA             : not visible (auto mode will use CPU)"),
            }
            for fname in ["prot_t5_xl_u50.t5enc", "molt5_base.t5enc", "catapro_heads.cphd", "substrates_default.catasub"] {
                match discover_asset(None, weights_dir.as_deref(), fname) {
                    Ok(p) => {
                        let mb = std::fs::metadata(&p).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
                        println!("Asset {:26}: {} ({:.2} MB)", fname, p.display(), mb);
                    }
                    Err(_) => println!("Asset {:26}: NOT FOUND", fname),
                }
            }
        }

        Commands::Predict {
            input,
            output,
            weights_dir,
            substrate_cache,
            no_substrate_cache,
            device,
            precision,
            gpu_id,
            max_tokens,
            threads,
            no_openblas,
        } => {
            configure_threads(threads);
            let t_all = Instant::now();
            let pairs = read_catapro_csv(&input)?;
            let t_load = Instant::now();
            let mut pipe = CataproPipeline::load(
                weights_dir.as_deref(),
                None,
                None,
                None,
                substrate_cache.as_deref(),
                !no_substrate_cache,
                device.into(),
                precision.into(),
                gpu_id,
                max_tokens,
                no_openblas,
            )?;
            let load_s = t_load.elapsed().as_secs_f64();
            let (preds, st) = pipe.predict_pairs(&pairs)?;
            write_catapro_csv(&output, &pairs, &preds)?;
            let total_s = t_all.elapsed().as_secs_f64();
            let infer_s = st.prott5_secs + st.substrate_secs + st.heads_secs;
            eprintln!(
                "[catapro-fast] backend={} | pairs={} (uniq_prot={}, uniq_smi={}, cache={}/{}) | load={:.3}s infer={:.3}s (prott5={:.3}s sbt={:.3}s heads={:.4}s) total={:.3}s | {:.1} pairs/s | vram={:.2} GB",
                pipe.prott5.label(),
                st.n_pairs,
                st.n_unique_prots,
                st.n_unique_substrates,
                st.n_cache_hits,
                st.n_unique_substrates,
                load_s,
                infer_s,
                st.prott5_secs,
                st.substrate_secs,
                st.heads_secs,
                total_s,
                st.n_pairs as f64 / infer_s.max(1e-9),
                pipe.prott5.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        Commands::Embed {
            input,
            output,
            per_residue,
            out_dtype,
            catapro_truncate,
            max_len,
            weights_dir,
            prott5_weights,
            device,
            precision,
            gpu_id,
            max_tokens,
            threads,
            no_openblas,
        } => {
            configure_threads(threads);
            let t_all = Instant::now();
            let recs = read_sequences(&input)?;
            if recs.is_empty() {
                bail!("no sequences found in {}", input.display());
            }
            let p5_path = discover_asset(prott5_weights.as_deref(), weights_dir.as_deref(), "prot_t5_xl_u50.t5enc")?;
            let w = T5Weights::load(&p5_path)?;
            let mut eng = T5Backend::new(&w, device.into(), precision.into(), gpu_id, max_tokens, no_openblas)?;

            let t_inf = Instant::now();
            let toks: Vec<Vec<i32>> = recs
                .par_iter()
                .map(|r| tokenize_prott5(&r.sequence, catapro_truncate, max_len))
                .collect();
            let total_res: usize = toks.iter().map(|v| v.len().saturating_sub(1)).sum();
            let (mean, per_tok) = eng.encode_batch(&w, &toks, per_residue)?;
            let inf_s = t_inf.elapsed().as_secs_f64();

            if per_residue {
                std::fs::create_dir_all(&output)?;
                let pts = per_tok.unwrap();
                for (rec, pt) in recs.iter().zip(pts.iter()) {
                    let safe_id: String = rec.id.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
                    let rows = pt.len() / w.cfg.d_model;
                    write_npy_2d(&output.join(format!("{safe_id}.npy")), pt, rows, w.cfg.d_model, out_dtype.into())?;
                }
            } else {
                write_npy_2d(&output, &mean, recs.len(), w.cfg.d_model, out_dtype.into())?;
            }
            eprintln!(
                "[catapro-fast embed] backend={} | seqs={} res={} | infer={:.3}s ({:.1} seq/s, {:.0} res/s) total={:.3}s",
                eng.label(),
                recs.len(),
                total_res,
                inf_s,
                recs.len() as f64 / inf_s.max(1e-9),
                total_res as f64 / inf_s.max(1e-9),
                t_all.elapsed().as_secs_f64(),
            );
        }

        Commands::CacheSubstrates {
            input,
            output,
            weights_dir,
            device,
            precision,
            gpu_id,
            threads,
        } => {
            configure_threads(threads);
            let mut smis: Vec<String> = if let Ok(pairs) = read_catapro_csv(&input) {
                pairs.into_iter().map(|p| p.smiles).collect()
            } else {
                std::fs::read_to_string(&input)?
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect()
            };
            smis.sort();
            smis.dedup();
            let m5_path = discover_asset(None, weights_dir.as_deref(), "molt5_base.t5enc")?;
            let w = T5Weights::load(&m5_path)?;
            let tok = UnigramTokenizer::from_pieces(&w.vocab);
            let mut eng = T5Backend::new(&w, device.into(), precision.into(), gpu_id, 4096, false)?;

            let t0 = Instant::now();
            let maccs_all: Vec<[f32; 167]> = smis.par_iter().map(|s| compute_maccs_167(s)).collect();
            let smi_toks: Vec<Vec<i32>> = smis.par_iter().map(|s| tok.encode(s)).collect();
            let (mol_embs, _) = eng.encode_batch(&w, &smi_toks, false)?;
            let mut entries = Vec::with_capacity(smis.len());
            for (i, s) in smis.into_iter().enumerate() {
                let mut f = Vec::with_capacity(935);
                f.extend_from_slice(&mol_embs[i * 768..(i + 1) * 768]);
                f.extend_from_slice(&maccs_all[i]);
                entries.push((s, f));
            }
            SubstrateCache::save(&output, entries)?;
            eprintln!(
                "[catapro-fast cache-substrates] wrote {} in {:.3}s",
                output.display(),
                t0.elapsed().as_secs_f64()
            );
        }

        Commands::Bench {
            input,
            warmup,
            repeats,
            weights_dir,
            no_substrate_cache,
            device,
            precision,
            gpu_id,
            max_tokens,
            threads,
            no_openblas,
        } => {
            configure_threads(threads);
            let pairs = read_catapro_csv(&input)?;
            let t_load = Instant::now();
            let mut pipe = CataproPipeline::load(
                weights_dir.as_deref(),
                None,
                None,
                None,
                None,
                !no_substrate_cache,
                device.into(),
                precision.into(),
                gpu_id,
                max_tokens,
                no_openblas,
            )?;
            let load_s = t_load.elapsed().as_secs_f64();

            for _ in 0..warmup {
                let _ = pipe.predict_pairs(&pairs)?;
            }
            let mut times = Vec::with_capacity(repeats);
            let mut last_st = None;
            for _ in 0..repeats {
                let t0 = Instant::now();
                let (_, st) = pipe.predict_pairs(&pairs)?;
                times.push(t0.elapsed().as_secs_f64());
                last_st = Some(st);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = times[times.len() / 2];
            let min_t = times[0];
            let max_t = times[times.len() - 1];
            let st = last_st.unwrap();
            println!(
                "BENCH backend={} pairs={} uniq_prot={} uniq_smi={} cache={}/{} load_s={:.4} median_s={:.4} min_s={:.4} max_s={:.4} pairs_per_s={:.1} prots_per_s={:.1} vram_mb={:.1}",
                pipe.prott5.label(),
                st.n_pairs,
                st.n_unique_prots,
                st.n_unique_substrates,
                st.n_cache_hits,
                st.n_unique_substrates,
                load_s,
                median,
                min_t,
                max_t,
                st.n_pairs as f64 / median.max(1e-9),
                st.n_unique_prots as f64 / median.max(1e-9),
                pipe.prott5.vram_bytes() as f64 / (1024.0 * 1024.0),
            );
        }
    }
    Ok(())
}
