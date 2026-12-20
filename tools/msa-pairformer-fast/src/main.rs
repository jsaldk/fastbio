use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use msa_pairformer_fast::engine_cpu::CpuMpfEngine;
use msa_pairformer_fast::engine_cuda::{parse_precision, pick_auto_batch, prec_name, probe_cuda, CudaMpfEngine, MPF_PREC_BF16, MPF_PREC_FP32};
use msa_pairformer_fast::msa::{load_mut_csv, load_mut_positions_json, log_softmax_26, parse_msa_tokens, write_scores_csv, DIM_LOGITS};
use msa_pairformer_fast::npy::{read_npy_i32_2d, write_npy_f32};
use msa_pairformer_fast::weights::MpfWeights;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DIM_MSA: usize = 464;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScoreMode {
    Masked,
    Unmasked,
}

fn parse_score_mode(s: &str) -> Result<ScoreMode> {
    match s.to_ascii_lowercase().as_str() {
        "masked" => Ok(ScoreMode::Masked),
        "unmasked" => Ok(ScoreMode::Unmasked),
        other => bail!("unknown --mode '{other}' (expected masked|unmasked)"),
    }
}

fn score_mode_name(m: ScoreMode) -> &'static str {
    match m {
        ScoreMode::Masked => "masked",
        ScoreMode::Unmasked => "unmasked",
    }
}

fn default_weights_path() -> PathBuf {
    if let Ok(env_path) = std::env::var("MSA_PAIRFORMER_MPF") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("msa_pairformer.mpf");
            if beside.is_file() {
                return beside;
            }
            if let Some(parent) = dir.parent() {
                let in_parent = parent.join("msa_pairformer.mpf");
                if in_parent.is_file() {
                    return in_parent;
                }
            }
        }
    }
    PathBuf::from("msa_pairformer.mpf")
}

fn resolve_weights_path(weights: Option<PathBuf>) -> PathBuf {
    weights.unwrap_or_else(default_weights_path)
}

#[derive(Parser, Debug)]
#[command(
    name = "msa-pairformer-fast",
    version,
    about = "Native Rust + C SIMD + dual CUDA 13/12 MSA-Pairformer inference & DMS scoring engine"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Commands>,

    /// Drop-in DMS mode: input MSA file (.a2m/.a3m/.fasta)
    #[arg(long)]
    msa: Option<PathBuf>,
    /// Drop-in DMS mode: input DMS CSV
    #[arg(long)]
    csv: Option<PathBuf>,
    /// Drop-in DMS mode: output CSV
    #[arg(short, long)]
    output: Option<PathBuf>,
    #[arg(long)]
    weights: Option<PathBuf>,
    #[arg(long, default_value = "auto")]
    device: String,
    #[arg(long, default_value = "bf16")]
    precision: String,
    /// Scoring mode: masked (per-position query masking) or unmasked (single forward WT-marginal)
    #[arg(long, default_value = "masked")]
    mode: String,
    #[arg(long, default_value_t = 0)]
    batch_size: usize,
    #[arg(long, default_value_t = 256)]
    max_seqs: usize,
    #[arg(long)]
    variant_column: Option<String>,
    #[arg(long)]
    mutant_column: Option<String>,
    #[arg(short = 't', long, default_value_t = 0)]
    threads: usize,
    #[arg(long, default_value_t = 0)]
    device_id: i32,
    #[arg(long, default_value_t = 1800)]
    vram_budget_mib: usize,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run forward pass on a tokenized MSA (.npy) and dump logits / optional contacts
    Forward {
        #[arg(long)]
        tokens: PathBuf,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "bf16")]
        precision: String,
        #[arg(long)]
        contacts: bool,
        /// Dump final query MSA representation query_embeddings.npy ([L, 464] float32, before LMHead.init_ln)
        #[arg(long)]
        embeddings: bool,
        /// Comma-separated 0-based query positions to mask (e.g. 1,2,3,4). Omit for unmasked.
        #[arg(long)]
        mask_positions: Option<String>,
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
    },
    /// Score DMS variants given a tokenized MSA (.npy) and mutation list (.json or .csv)
    Score {
        #[arg(long)]
        tokens: PathBuf,
        #[arg(long)]
        muts: PathBuf,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "bf16")]
        precision: String,
        /// Scoring mode: masked (per-position query masking) or unmasked (single forward WT-marginal)
        #[arg(long, default_value = "masked")]
        mode: String,
        /// Batch size (0 = auto inside --vram-budget-mib)
        #[arg(long, default_value_t = 0)]
        batch_size: usize,
        #[arg(long, default_value_t = 1800)]
        vram_budget_mib: usize,
        #[arg(long)]
        variant_column: Option<String>,
        #[arg(long)]
        mutant_column: Option<String>,
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
    },
}

fn configure_threads(t: usize) {
    if t > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }
}

fn resolve_cuda(device: &str, device_id: i32) -> Result<bool> {
    match device.to_ascii_lowercase().as_str() {
        "cpu" => Ok(false),
        "cuda" | "gpu" => {
            if probe_cuda(device_id).is_some() {
                Ok(true)
            } else {
                bail!("--device cuda requested but no usable CUDA library/GPU found")
            }
        }
        "auto" => Ok(probe_cuda(device_id).is_some()),
        other => bail!("unknown --device '{other}' (expected auto|cuda|cpu)"),
    }
}

fn run_forward(
    tokens_path: &Path,
    weights_path: &Path,
    out_dir: &Path,
    device: &str,
    precision_str: &str,
    contacts: bool,
    embeddings: bool,
    mask_positions_arg: Option<&str>,
    threads: usize,
    device_id: i32,
) -> Result<()> {
    configure_threads(threads);
    std::fs::create_dir_all(out_dir)?;
    let (s, l, tokens) = read_npy_i32_2d(tokens_path)?;
    let weights = MpfWeights::load(weights_path)?;
    let use_cuda = resolve_cuda(device, device_id)?;
    let prec = parse_precision(precision_str)?;

    let mask_list: Vec<Option<usize>> = if let Some(raw) = mask_positions_arg {
        raw.split(',')
            .filter(|p| !p.trim().is_empty())
            .map(|p| p.trim().parse::<usize>().map(Some).context("parse mask position"))
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![None]
    };

    let t0 = Instant::now();
    if use_cuda {
        let max_b = 1;
        let t_load = Instant::now();
        let mut eng = CudaMpfEngine::new(&weights, device_id, prec, max_b, s, l)?;
        eng.upload_tokens(&tokens, s, l)?;
        let load_s = t_load.elapsed().as_secs_f64();
        eprintln!(
            "[cuda] dev={} prec={} lib={} weights={:.1}MiB slab={:.1}MiB load={:.3}s shape=[{s},{l}]",
            eng.device_name,
            prec_name(eng.precision),
            eng.lib_path.display(),
            eng.vram_weights_bytes as f64 / 1048576.0,
            eng.vram_slab_bytes as f64 / 1048576.0,
            load_s
        );

        if mask_positions_arg.is_none() {
            let mut logits = vec![0.0f32; l * DIM_LOGITS];
            let mut cb = if contacts { Some(vec![0.0f32; l * l]) } else { None };
            let mut cf = if contacts { Some(vec![0.0f32; l * l]) } else { None };
            let mut q_emb = if embeddings { Some(vec![0.0f32; l * DIM_MSA]) } else { None };
            let tf = Instant::now();
            eng.forward_batch(
                &[-1],
                contacts,
                Some(&mut logits),
                cb.as_deref_mut(),
                cf.as_deref_mut(),
                q_emb.as_deref_mut(),
            )?;
            let fwd_s = tf.elapsed().as_secs_f64();
            write_npy_f32(&out_dir.join("logits.npy"), &[1, 1, l, DIM_LOGITS], &logits)?;
            if let Some(c) = &cb {
                write_npy_f32(&out_dir.join("cb_contacts.npy"), &[1, l, l], c)?;
            }
            if let Some(c) = &cf {
                write_npy_f32(&out_dir.join("confind_contacts.npy"), &[1, l, l], c)?;
            }
            if let Some(e) = &q_emb {
                write_npy_f32(&out_dir.join("query_embeddings.npy"), &[l, DIM_MSA], e)?;
            }
            eprintln!("[cuda] unmasked forward={:.4}s total={:.4}s", fwd_s, t0.elapsed().as_secs_f64());
        } else {
            let mut masked = vec![0.0f32; mask_list.len() * DIM_LOGITS];
            let mut masked_emb = if embeddings {
                Some(vec![0.0f32; mask_list.len() * l * DIM_MSA])
            } else {
                None
            };
            let tf = Instant::now();
            for (i, mp) in mask_list.iter().enumerate() {
                let p = mp.unwrap() as i32;
                if let Some(ref mut emb_all) = masked_emb {
                    let mut full_logits = vec![0.0f32; l * DIM_LOGITS];
                    let row_emb = &mut emb_all[i * l * DIM_MSA..(i + 1) * l * DIM_MSA];
                    eng.forward_batch(&[p], false, Some(&mut full_logits), None, None, Some(row_emb))?;
                    let pu = p as usize;
                    masked[i * DIM_LOGITS..(i + 1) * DIM_LOGITS]
                        .copy_from_slice(&full_logits[pu * DIM_LOGITS..(pu + 1) * DIM_LOGITS]);
                } else {
                    eng.score_batch(&[p], &mut masked[i * DIM_LOGITS..(i + 1) * DIM_LOGITS])?;
                }
            }
            let fwd_s = tf.elapsed().as_secs_f64();
            write_npy_f32(&out_dir.join("masked_logits.npy"), &[mask_list.len(), DIM_LOGITS], &masked)?;
            if let Some(emb_all) = &masked_emb {
                write_npy_f32(
                    &out_dir.join("masked_query_embeddings.npy"),
                    &[mask_list.len(), l, DIM_MSA],
                    emb_all,
                )?;
            }
            eprintln!(
                "[cuda] masked {} pos forward={:.4}s total={:.4}s",
                mask_list.len(),
                fwd_s,
                t0.elapsed().as_secs_f64()
            );
        }
    } else {
        if prec == MPF_PREC_BF16 {
            eprintln!("[cpu] note: CPU engine runs IEEE fp32 (exact)");
        }
        let t_load = Instant::now();
        let eng = CpuMpfEngine::from_weights(&weights);
        let load_s = t_load.elapsed().as_secs_f64();
        eprintln!(
            "[cpu] backend={} threads={} load={:.3}s shape=[{s},{l}]",
            CpuMpfEngine::backend_desc(),
            rayon::current_num_threads(),
            load_s
        );
        if mask_positions_arg.is_none() {
            let tf = Instant::now();
            let (logits, cb, cf, q_emb) = eng.forward_with_embeddings(&tokens, s, l, None, contacts);
            let fwd_s = tf.elapsed().as_secs_f64();
            write_npy_f32(&out_dir.join("logits.npy"), &[1, 1, l, DIM_LOGITS], &logits)?;
            if let Some(c) = &cb {
                write_npy_f32(&out_dir.join("cb_contacts.npy"), &[1, l, l], c)?;
            }
            if let Some(c) = &cf {
                write_npy_f32(&out_dir.join("confind_contacts.npy"), &[1, l, l], c)?;
            }
            if embeddings {
                write_npy_f32(&out_dir.join("query_embeddings.npy"), &[l, DIM_MSA], &q_emb)?;
            }
            eprintln!("[cpu] unmasked forward={:.4}s total={:.4}s", fwd_s, t0.elapsed().as_secs_f64());
        } else {
            let mut masked = vec![0.0f32; mask_list.len() * DIM_LOGITS];
            let mut masked_emb = if embeddings {
                Some(vec![0.0f32; mask_list.len() * l * DIM_MSA])
            } else {
                None
            };
            let tf = Instant::now();
            for (i, mp) in mask_list.iter().enumerate() {
                let pos = mp.unwrap();
                let (logits, _, _, q_emb) = eng.forward_with_embeddings(&tokens, s, l, Some(pos), false);
                masked[i * DIM_LOGITS..(i + 1) * DIM_LOGITS]
                    .copy_from_slice(&logits[pos * DIM_LOGITS..(pos + 1) * DIM_LOGITS]);
                if let Some(ref mut emb_all) = masked_emb {
                    emb_all[i * l * DIM_MSA..(i + 1) * l * DIM_MSA].copy_from_slice(&q_emb);
                }
            }
            let fwd_s = tf.elapsed().as_secs_f64();
            write_npy_f32(&out_dir.join("masked_logits.npy"), &[mask_list.len(), DIM_LOGITS], &masked)?;
            if let Some(emb_all) = &masked_emb {
                write_npy_f32(
                    &out_dir.join("masked_query_embeddings.npy"),
                    &[mask_list.len(), l, DIM_MSA],
                    emb_all,
                )?;
            }
            eprintln!(
                "[cpu] masked {} pos forward={:.4}s total={:.4}s",
                mask_list.len(),
                fwd_s,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

fn run_score_tokens(
    tokens: &[i32],
    s: usize,
    l: usize,
    mut_path: &Path,
    weights_path: &Path,
    output_csv: &Path,
    device: &str,
    precision_str: &str,
    mode_str: &str,
    batch_size_arg: usize,
    vram_budget_mib: usize,
    variant_col: Option<&str>,
    mutant_col: Option<&str>,
    threads: usize,
    device_id: i32,
) -> Result<()> {
    configure_threads(threads);
    let t_total = Instant::now();
    let mode = parse_score_mode(mode_str)?;
    let spec = if mut_path.extension().and_then(|e| e.to_str()) == Some("json") {
        load_mut_positions_json(mut_path)?
    } else {
        load_mut_csv(mut_path, variant_col, mutant_col, l)?
    };
    let n_pos = spec.positions.len();
    let weights = MpfWeights::load(weights_path)?;
    let use_cuda = resolve_cuda(device, device_id)?;
    let prec = parse_precision(precision_str)?;
    let mut token_lookup: HashMap<String, f32> = HashMap::new();

    if use_cuda {
        let mut budget_bytes = vram_budget_mib.max(512) * 1024 * 1024;
        if let Some((_, _, _, free_mem, _, _)) = probe_cuda(device_id) {
            if free_mem > 0 {
                budget_bytes = budget_bytes.min(free_mem.saturating_mul(9) / 10);
            }
        }
        let bsize = if mode == ScoreMode::Unmasked {
            1
        } else if batch_size_arg > 0 {
            batch_size_arg.min(n_pos.max(1))
        } else {
            pick_auto_batch(prec, s, l, n_pos, budget_bytes)
        };
        let t_load = Instant::now();
        let mut eng = CudaMpfEngine::new(&weights, device_id, prec, bsize, s, l)?;
        eng.upload_tokens(tokens, s, l)?;
        let load_s = t_load.elapsed().as_secs_f64();
        let t_score = Instant::now();
        let mut n_batches = 0usize;
        if mode == ScoreMode::Unmasked {
            let mut logits = vec![0.0f32; l * DIM_LOGITS];
            eng.forward_batch(&[-1], false, Some(&mut logits), None, None, None)?;
            for (pos, pairs) in &spec.positions {
                let lp = log_softmax_26(&logits[pos * DIM_LOGITS..(pos + 1) * DIM_LOGITS]);
                for pr in pairs {
                    if pr.wt_idx < DIM_LOGITS && pr.mt_idx < DIM_LOGITS {
                        let key = format!("{}{}{}", pr.wt_aa, pos + 1, pr.mt_aa);
                        token_lookup.insert(key, lp[pr.mt_idx] - lp[pr.wt_idx]);
                    }
                }
            }
            n_batches = 1;
        } else {
            let mut buf = vec![0.0f32; bsize * DIM_LOGITS];
            for chunk in spec.positions.chunks(bsize) {
                let mpos: Vec<i32> = chunk.iter().map(|(p, _)| *p as i32).collect();
                eng.score_batch(&mpos, &mut buf[..chunk.len() * DIM_LOGITS])?;
                for (bi, (pos, pairs)) in chunk.iter().enumerate() {
                    let lp = log_softmax_26(&buf[bi * DIM_LOGITS..(bi + 1) * DIM_LOGITS]);
                    for pr in pairs {
                        if pr.wt_idx < DIM_LOGITS && pr.mt_idx < DIM_LOGITS {
                            let key = format!("{}{}{}", pr.wt_aa, pos + 1, pr.mt_aa);
                            token_lookup.insert(key, lp[pr.mt_idx] - lp[pr.wt_idx]);
                        }
                    }
                }
                n_batches += 1;
            }
        }
        let score_s = t_score.elapsed().as_secs_f64();
        write_scores_csv(output_csv, &spec, &token_lookup)?;
        let total_s = t_total.elapsed().as_secs_f64();
        eprintln!(
            "[cuda] dev={} prec={} mode={} lib={} shape=[{s},{l}] batch={bsize} n_pos={n_pos} n_batches={n_batches} weights={:.1}MiB slab={:.1}MiB load={load_s:.3}s scoring={score_s:.4}s total={total_s:.4}s out={}",
            eng.device_name,
            prec_name(eng.precision),
            score_mode_name(mode),
            eng.lib_path.display(),
            eng.vram_weights_bytes as f64 / 1048576.0,
            eng.vram_slab_bytes as f64 / 1048576.0,
            output_csv.display()
        );
    } else {
        let eng = CpuMpfEngine::from_weights(&weights);
        let t_score = Instant::now();
        if mode == ScoreMode::Unmasked {
            let (logits, _, _) = eng.forward(tokens, s, l, None, false);
            for (pos, pairs) in &spec.positions {
                let lp = log_softmax_26(&logits[pos * DIM_LOGITS..(pos + 1) * DIM_LOGITS]);
                for pr in pairs {
                    if pr.wt_idx < DIM_LOGITS && pr.mt_idx < DIM_LOGITS {
                        let key = format!("{}{}{}", pr.wt_aa, pos + 1, pr.mt_aa);
                        token_lookup.insert(key, lp[pr.mt_idx] - lp[pr.wt_idx]);
                    }
                }
            }
        } else {
            for (pos, pairs) in &spec.positions {
                let (logits, _, _) = eng.forward(tokens, s, l, Some(*pos), false);
                let lp = log_softmax_26(&logits[pos * DIM_LOGITS..(pos + 1) * DIM_LOGITS]);
                for pr in pairs {
                    if pr.wt_idx < DIM_LOGITS && pr.mt_idx < DIM_LOGITS {
                        let key = format!("{}{}{}", pr.wt_aa, pos + 1, pr.mt_aa);
                        token_lookup.insert(key, lp[pr.mt_idx] - lp[pr.wt_idx]);
                    }
                }
            }
        }
        let score_s = t_score.elapsed().as_secs_f64();
        write_scores_csv(output_csv, &spec, &token_lookup)?;
        eprintln!(
            "[cpu] backend={} mode={} shape=[{s},{l}] n_pos={n_pos} scoring={score_s:.4}s total={:.4}s out={}",
            CpuMpfEngine::backend_desc(),
            score_mode_name(mode),
            t_total.elapsed().as_secs_f64(),
            output_csv.display()
        );
    }
    let _ = (MPF_PREC_BF16, MPF_PREC_FP32);
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Some(Commands::Forward {
            tokens,
            weights,
            out_dir,
            device,
            precision,
            contacts,
            embeddings,
            mask_positions,
            threads,
            device_id,
        }) => {
            let weights = resolve_weights_path(weights);
            run_forward(
                &tokens,
                &weights,
                &out_dir,
                &device,
                &precision,
                contacts,
                embeddings,
                mask_positions.as_deref(),
                threads,
                device_id,
            )
        }
        Some(Commands::Score {
            tokens,
            muts,
            weights,
            output,
            device,
            precision,
            mode,
            batch_size,
            vram_budget_mib,
            variant_column,
            mutant_column,
            threads,
            device_id,
        }) => {
            let (s, l, tok) = read_npy_i32_2d(&tokens)?;
            let weights = resolve_weights_path(weights);
            run_score_tokens(
                &tok,
                s,
                l,
                &muts,
                &weights,
                &output,
                &device,
                &precision,
                &mode,
                batch_size,
                vram_budget_mib,
                variant_column.as_deref(),
                mutant_column.as_deref(),
                threads,
                device_id,
            )
        }
        None => {
            let msa = cli.msa.context("provide a subcommand (forward|score) or --msa --csv -o")?;
            let csv = cli.csv.context("--csv is required in drop-in DMS mode")?;
            let out = cli.output.context("-o/--output is required in drop-in DMS mode")?;
            let (s, l, tok, _q) = parse_msa_tokens(&msa, cli.max_seqs)?;
            let weights = resolve_weights_path(cli.weights);
            run_score_tokens(
                &tok,
                s,
                l,
                &csv,
                &weights,
                &out,
                &cli.device,
                &cli.precision,
                &cli.mode,
                cli.batch_size,
                cli.vram_budget_mib,
                cli.variant_column.as_deref(),
                cli.mutant_column.as_deref(),
                cli.threads,
                cli.device_id,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_score_mode() {
        assert_eq!(parse_score_mode("masked").unwrap(), ScoreMode::Masked);
        assert_eq!(parse_score_mode("MASKED").unwrap(), ScoreMode::Masked);
        assert_eq!(parse_score_mode("unmasked").unwrap(), ScoreMode::Unmasked);
        assert_eq!(parse_score_mode("Unmasked").unwrap(), ScoreMode::Unmasked);
        assert!(parse_score_mode("invalid").is_err());
    }
}
