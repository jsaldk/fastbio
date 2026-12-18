use anyhow::{bail, Context, Result};
use clap::Parser;
use squidly_fast::esm2::{parse_precision, Esm2Engine};
use squidly_fast::fasta::read_fasta;
use squidly_fast::squidly_head::{predict_ensemble, SquidlyPrediction};
use squidly_fast::weights::{Esm2Weights, SquidlyWeights};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "squidly-fast",
    version = env!("CARGO_PKG_VERSION"),
    about = "Native Rust + C + dual CUDA 13/12 ESM2-3B & Squidly catalytic residue predictor"
)]
struct Cli {
    /// Input FASTA (or .fasta.gz) file
    #[arg(short = 'i', long = "input")]
    input: PathBuf,

    /// Output path (TSV/CSV/JSON for predictions, or binary file/dir for --embed-only)
    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,

    /// Output format: tsv | csv | json (default: tsv)
    #[arg(long = "format", default_value = "tsv")]
    format: String,

    /// Dump per-residue 2560-D ESM2-3B embeddings only (skips Squidly ensemble heads)
    #[arg(long = "embed-only", default_value_t = false)]
    embed_only: bool,

    /// Include full per-residue mean probabilities & variances in JSON output
    #[arg(long = "per-residue", default_value_t = false)]
    per_residue: bool,

    /// Compute device: auto | cuda | cpu
    #[arg(long = "device", default_value = "auto")]
    device: String,

    /// CUDA device index
    #[arg(long = "device-id", default_value_t = 0)]
    device_id: i32,

    /// GPU compute precision: fp16 | bf16 | tf32 | fp32
    #[arg(long = "precision", default_value = "fp16")]
    precision: String,

    /// Maximum tokens per VarLen GPU micro-batch (default: 4096)
    #[arg(long = "max-tokens", default_value_t = 4096)]
    max_tokens: usize,

    /// Mean probability threshold for calling catalytic residues (upstream default: 0.6)
    #[arg(long = "mean-prob", default_value_t = 0.6)]
    mean_prob: f64,

    /// Ensemble variance threshold for calling catalytic residues (upstream default: 0.225)
    #[arg(long = "mean-var", default_value_t = 0.225)]
    mean_var: f64,

    /// Path to exported ESM2 weights (.esm2)
    #[arg(
        long = "esm2-weights",
        env = "SQUIDLY_ESM2_WEIGHTS",
        default_value = "esm2_3b_fp16.esm2"
    )]
    esm2_weights: PathBuf,

    /// Path to exported Squidly 5-model ensemble weights (.sqdy)
    #[arg(
        long = "squidly-weights",
        env = "SQUIDLY_HEAD_WEIGHTS",
        default_value = "squidly_3b_ensemble.sqdy"
    )]
    squidly_weights: PathBuf,

    /// Number of CPU threads for Squidly heads / CPU fallback
    #[arg(short = 't', long = "threads", default_value_t = 8)]
    threads: usize,
}

fn write_embeddings_bin(path: &PathBuf, ids: &[String], embs: &[Vec<f32>], d_model: usize) -> Result<()> {
    let f = File::create(path).with_context(|| format!("Failed to create {}", path.display()))?;
    let mut w = BufWriter::new(f);
    // Simple self-describing binary format: magic "ESM2EMBS" + u32 n_seqs + u32 d_model
    // For each seq: u32 id_len + id_bytes + u32 seq_len + [seq_len * d_model] f32
    w.write_all(b"ESM2EMBS")?;
    w.write_all(&(ids.len() as u32).to_le_bytes())?;
    w.write_all(&(d_model as u32).to_le_bytes())?;
    for (id, emb) in ids.iter().zip(embs.iter()) {
        let idb = id.as_bytes();
        let seq_len = emb.len() / d_model;
        w.write_all(&(idb.len() as u32).to_le_bytes())?;
        w.write_all(idb)?;
        w.write_all(&(seq_len as u32).to_le_bytes())?;
        w.write_all(bytemuck::cast_slice(emb))?;
    }
    w.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(cli.threads.max(1))
        .build_global();

    let t_total = Instant::now();
    let records = read_fasta(&cli.input)?;
    if records.is_empty() {
        bail!("No FASTA records found in {}", cli.input.display());
    }
    let total_res: usize = records.iter().map(|r| r.seq.len()).sum();

    let t_load = Instant::now();
    let esm2_w = Esm2Weights::open(&cli.esm2_weights)?;
    let prec = parse_precision(&cli.precision)?;
    let esm2 = Esm2Engine::new(&esm2_w, &cli.device, cli.device_id, prec, cli.max_tokens)?;
    let squidly_w = if cli.embed_only {
        None
    } else {
        Some(SquidlyWeights::open(&cli.squidly_weights)?)
    };
    let load_s = t_load.elapsed().as_secs_f64();
    eprintln!(
        "[squidly-fast] Loaded {} sequences ({} residues) | backend: {} | load={:.2}s",
        records.len(),
        total_res,
        esm2.describe(),
        load_s
    );

    let t_esm = Instant::now();
    let seq_refs: Vec<&str> = records.iter().map(|r| r.seq.as_str()).collect();
    let embs = esm2.encode_sequences(&seq_refs)?;
    let esm_s = t_esm.elapsed().as_secs_f64();
    eprintln!(
        "[squidly-fast] ESM2-3B encoded {} seqs ({} res) in {:.3}s ({:.1} res/s, {:.2} seq/s)",
        records.len(),
        total_res,
        esm_s,
        total_res as f64 / esm_s.max(1e-9),
        records.len() as f64 / esm_s.max(1e-9),
    );

    if cli.embed_only {
        let out_path = cli
            .output
            .unwrap_or_else(|| PathBuf::from("esm2_embeddings.bin"));
        let ids: Vec<String> = records.iter().map(|r| r.id.clone()).collect();
        write_embeddings_bin(&out_path, &ids, &embs, esm2.d_model())?;
        eprintln!(
            "[squidly-fast] Wrote per-residue {}-D embeddings to {} (total={:.3}s)",
            esm2.d_model(),
            out_path.display(),
            t_total.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    let t_head = Instant::now();
    let sq_w = squidly_w.as_ref().unwrap();
    let mut preds: Vec<SquidlyPrediction> = Vec::with_capacity(records.len());
    for (rec, emb) in records.iter().zip(embs.iter()) {
        preds.push(predict_ensemble(
            sq_w,
            &rec.id,
            emb,
            rec.seq.len(),
            cli.mean_prob,
            cli.mean_var,
        ));
    }
    let head_s = t_head.elapsed().as_secs_f64();
    let inf_s = esm_s + head_s;
    eprintln!(
        "[squidly-fast] Squidly 5-model ensemble in {:.3}s | end-to-end inference={:.3}s ({:.1} res/s, {:.2} seq/s)",
        head_s,
        inf_s,
        total_res as f64 / inf_s.max(1e-9),
        records.len() as f64 / inf_s.max(1e-9),
    );

    let mut out: Box<dyn Write> = match &cli.output {
        Some(p) => Box::new(BufWriter::new(
            File::create(p).with_context(|| format!("Failed to create {}", p.display()))?,
        )),
        None => Box::new(BufWriter::new(std::io::stdout())),
    };

    match cli.format.to_ascii_lowercase().as_str() {
        "tsv" => {
            writeln!(out, "label\tseq_len\tSquidly_Ensemble_Residues\tmax_mean_prob")?;
            for p in &preds {
                let max_p = p.mean_probs.iter().copied().fold(0.0f32, f32::max);
                writeln!(out, "{}\t{}\t{}\t{:.6}", p.id, p.seq_len, p.residues_str, max_p)?;
            }
        }
        "csv" => {
            writeln!(out, "label,Squidly_Ensemble_Residues")?;
            for p in &preds {
                writeln!(out, "{},{}", p.id, p.residues_str)?;
            }
        }
        "json" => {
            if cli.per_residue {
                serde_json::to_writer_pretty(&mut out, &preds)?;
            } else {
                #[derive(serde::Serialize)]
                struct CompactPred<'a> {
                    label: &'a str,
                    seq_len: usize,
                    residues: &'a [usize],
                    #[serde(rename = "Squidly_Ensemble_Residues")]
                    residues_str: &'a str,
                    max_mean_prob: f32,
                }
                let compact: Vec<CompactPred> = preds
                    .iter()
                    .map(|p| CompactPred {
                        label: &p.id,
                        seq_len: p.seq_len,
                        residues: &p.residues,
                        residues_str: &p.residues_str,
                        max_mean_prob: p.mean_probs.iter().copied().fold(0.0f32, f32::max),
                    })
                    .collect();
                serde_json::to_writer_pretty(&mut out, &compact)?;
            }
            writeln!(out)?;
        }
        other => bail!("Unsupported --format '{other}' (expected tsv|csv|json)"),
    }
    out.flush()?;
    Ok(())
}
