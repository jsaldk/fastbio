//! High-throughput batch prediction pipeline (`predict`, `--batch-dir`, `--fasta-batch`).

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::os::raw::c_int;
use std::path::{Path, PathBuf};

use crate::cuda::{DeviceMode, OwnedCudaSession};
use crate::mtx::{build_stage1_feat_slab, parse_mtx_file, MtxProfile};
use crate::seq2mtx::{read_multi_fasta, seq_to_mtx_profile};
use crate::stage1::{format_ss, run_stage1_cpu, run_stage1_gpu};
use crate::stage2::{
    format_horiz, format_ss2, run_stage2_batch_cpu, run_stage2_batch_gpu, Stage2Result,
};
use crate::weights::{load_stage1_ensemble, load_stage2_weights};

const BATCH_MAX_RES_CHUNK: usize = 32_768;

/// Match stock `psipred -> .ss (%6.3f) -> psipass2` 3-decimal quantization so `predict`
/// produces 100.00% byte-exact parity with the 3-step stock pipeline.
#[inline]
fn quantize_ss_probs(probs: &mut [[f32; 3]]) {
    for p in probs.iter_mut() {
        for v in p.iter_mut() {
            *v = (((*v as f64) * 1000.0).round_ties_even() / 1000.0) as f32;
        }
    }
}

pub struct PredictConfig {
    pub weights_dir: PathBuf,
    pub single: bool,
    pub stage1_weights: Vec<PathBuf>,
    pub stage2_weight: Option<PathBuf>,
    pub iters: i32,
    pub dca: f32,
    pub dcb: f32,
    pub fasta_input: Option<PathBuf>,
    pub mtx_list: Option<PathBuf>,
    pub output: PathBuf,
    pub format: Option<String>,
    pub device: DeviceMode,
    pub simd_level: c_int,
    pub threads: usize,
    pub weights_cache: Option<PathBuf>,
}

fn sanitize_filename(id: &str) -> String {
    let mut s: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        s.push_str("seq");
    }
    if s.len() > 120 {
        s.truncate(120);
    }
    s
}

fn open_gpu_session(
    device: DeviceMode,
    s1_models: &[crate::weights::Stage1Weights],
    s2_model: Option<&crate::weights::Stage2Weights>,
) -> Result<Option<OwnedCudaSession>, String> {
    match device {
        DeviceMode::Cpu => Ok(None),
        DeviceMode::Gpu => Ok(Some(OwnedCudaSession::open(s1_models, s2_model)?)),
        DeviceMode::Auto => Ok(OwnedCudaSession::open(s1_models, s2_model).ok()),
    }
}

/// Run batched Stage-1 (`psipred --batch-dir` or `--fasta-batch`).
#[allow(clippy::too_many_arguments)]
pub fn run_stage1_batch_cmd(
    ids: &[String],
    profiles: &[MtxProfile],
    weight_paths: &[PathBuf],
    out_path: Option<&Path>,
    device: DeviceMode,
    simd_level: c_int,
    threads: usize,
    weights_cache: Option<&Path>,
) -> Result<(), String> {
    let models = load_stage1_ensemble(weight_paths, threads, weights_cache)?;
    let gpu_session = open_gpu_session(device, &models, None)?;

    let mut all_probs: Vec<[f32; 3]> = Vec::with_capacity(profiles.iter().map(|p| p.seq.len()).sum());
    if let Some(ref session) = gpu_session {
        let mut idx = 0usize;
        while idx < profiles.len() {
            let mut end = idx;
            let mut res_sum = 0usize;
            while end < profiles.len()
                && (end == idx || res_sum + profiles[end].seq.len() <= BATCH_MAX_RES_CHUNK)
            {
                res_sum += profiles[end].seq.len();
                end += 1;
            }
            let slab = build_stage1_feat_slab(&profiles[idx..end]);
            let chunk = run_stage1_gpu(&slab, session)?;
            all_probs.extend_from_slice(&chunk);
            idx = end;
        }
    } else {
        let mut idx = 0usize;
        while idx < profiles.len() {
            let mut end = idx;
            let mut res_sum = 0usize;
            while end < profiles.len()
                && (end == idx || res_sum + profiles[end].seq.len() <= BATCH_MAX_RES_CHUNK)
            {
                res_sum += profiles[end].seq.len();
                end += 1;
            }
            let slab = build_stage1_feat_slab(&profiles[idx..end]);
            let chunk = run_stage1_cpu(&slab, &models, simd_level, threads);
            all_probs.extend_from_slice(&chunk);
            idx = end;
        }
    }

    let mut offset = 0usize;
    if let Some(op) = out_path {
        let is_dir = op.is_dir()
            || op.to_string_lossy().ends_with('/')
            || op.extension().is_none();
        if is_dir {
            fs::create_dir_all(op)
                .map_err(|e| format!("Cannot create output dir '{}': {e}", op.display()))?;
            for (i, prof) in profiles.iter().enumerate() {
                let len = prof.seq.len();
                let ss = format_ss(&prof.seq, &all_probs[offset..offset + len]);
                let fname = format!("{}.ss", sanitize_filename(&ids[i]));
                fs::write(op.join(fname), ss)
                    .map_err(|e| format!("Failed writing .ss output: {e}"))?;
                offset += len;
            }
        } else {
            let f = File::create(op)
                .map_err(|e| format!("Cannot create output file '{}': {e}", op.display()))?;
            let mut w = BufWriter::new(f);
            for (i, prof) in profiles.iter().enumerate() {
                let len = prof.seq.len();
                let _ = writeln!(w, ">{}", ids[i]);
                let ss = format_ss(&prof.seq, &all_probs[offset..offset + len]);
                w.write_all(ss.as_bytes())
                    .map_err(|e| format!("Failed writing .ss output: {e}"))?;
                offset += len;
            }
            w.flush().map_err(|e| format!("Failed flushing output: {e}"))?;
        }
    } else {
        let stdout = std::io::stdout();
        let mut w = BufWriter::new(stdout.lock());
        for (i, prof) in profiles.iter().enumerate() {
            let len = prof.seq.len();
            if profiles.len() > 1 {
                let _ = writeln!(w, ">{}", ids[i]);
            }
            let ss = format_ss(&prof.seq, &all_probs[offset..offset + len]);
            w.write_all(ss.as_bytes())
                .map_err(|e| format!("Failed writing stdout: {e}"))?;
            offset += len;
        }
        w.flush().map_err(|e| format!("Failed flushing stdout: {e}"))?;
    }
    Ok(())
}

/// Run full end-to-end Stage-1 + Stage-2 batch prediction (`psipred-fast predict`).
pub fn run_predict_pipeline(cfg: &PredictConfig) -> Result<(), String> {
    let s1_paths = if !cfg.stage1_weights.is_empty() {
        cfg.stage1_weights.clone()
    } else if cfg.single {
        vec![
            cfg.weights_dir.join("weights_s.dat"),
            cfg.weights_dir.join("weights_s.dat2"),
            cfg.weights_dir.join("weights_s.dat3"),
        ]
    } else {
        vec![
            cfg.weights_dir.join("weights.dat"),
            cfg.weights_dir.join("weights.dat2"),
            cfg.weights_dir.join("weights.dat3"),
        ]
    };
    let s2_path = cfg
        .stage2_weight
        .clone()
        .unwrap_or_else(|| cfg.weights_dir.join("weights_p2.dat"));

    // Load inputs
    let mut ids: Vec<String> = Vec::new();
    let mut profiles: Vec<MtxProfile> = Vec::new();

    if let Some(ref fa) = cfg.fasta_input {
        let recs = read_multi_fasta(fa)?;
        ids.reserve(recs.len());
        profiles.reserve(recs.len());
        for r in recs {
            ids.push(r.id);
            profiles.push(seq_to_mtx_profile(r.seq));
        }
    } else if let Some(ref list_path) = cfg.mtx_list {
        let raw = fs::read_to_string(list_path)
            .map_err(|e| format!("Cannot read --mtx-list '{}': {e}", list_path.display()))?;
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let p = PathBuf::from(t);
            let stem = p
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("seq_{}", ids.len() + 1));
            let prof = parse_mtx_file(&p)?;
            ids.push(stem);
            profiles.push(prof);
        }
        if profiles.is_empty() {
            return Err("No valid .mtx entries found in --mtx-list".to_string());
        }
    } else {
        return Err("predict requires either -i <multi.fasta> or --mtx-list <file>".to_string());
    }

    // Load weights ONCE for entire cohort
    let s1_models = load_stage1_ensemble(&s1_paths, cfg.threads, cfg.weights_cache.as_deref())?;
    let s2_model = load_stage2_weights(&s2_path, cfg.weights_cache.as_deref())?;
    let gpu_session = open_gpu_session(cfg.device, &s1_models, Some(&s2_model))?;

    let mut s2_results: Vec<Stage2Result> = Vec::with_capacity(profiles.len());

    if let Some(ref session) = gpu_session {
        let mut idx = 0usize;
        while idx < profiles.len() {
            let mut end = idx;
            let mut res_sum = 0usize;
            while end < profiles.len()
                && (end == idx || res_sum + profiles[end].seq.len() <= BATCH_MAX_RES_CHUNK)
            {
                res_sum += profiles[end].seq.len();
                end += 1;
            }
            let slab = build_stage1_feat_slab(&profiles[idx..end]);
            let mut s1_probs = run_stage1_gpu(&slab, session)?;
            quantize_ss_probs(&mut s1_probs);
            let chunk_s2 = run_stage2_batch_gpu(
                &s1_probs,
                &slab.seq_offsets,
                cfg.iters,
                cfg.dca,
                cfg.dcb,
                session,
            )?;
            s2_results.extend(chunk_s2);
            idx = end;
        }
        if std::env::var_os("PSIPRED_FAST_STATS").is_some() {
            let vram_mib = (session.peak_vram_bytes() as f64) / (1024.0 * 1024.0);
            eprintln!(
                "[psipred-fast] device={} lib={} allocated_vram_mib={:.2}",
                session.backend.device_name, session.backend.lib_path, vram_mib
            );
        }
    } else {
        let mut idx = 0usize;
        while idx < profiles.len() {
            let mut end = idx;
            let mut res_sum = 0usize;
            while end < profiles.len()
                && (end == idx || res_sum + profiles[end].seq.len() <= BATCH_MAX_RES_CHUNK)
            {
                res_sum += profiles[end].seq.len();
                end += 1;
            }
            let slab = build_stage1_feat_slab(&profiles[idx..end]);
            let mut s1_probs = run_stage1_cpu(&slab, &s1_models, cfg.simd_level, cfg.threads);
            quantize_ss_probs(&mut s1_probs);
            let chunk_s2 = run_stage2_batch_cpu(
                &s1_probs,
                &slab.seq_offsets,
                &s2_model,
                cfg.iters,
                cfg.dca,
                cfg.dcb,
                cfg.simd_level,
                cfg.threads,
            );
            s2_results.extend(chunk_s2);
            idx = end;
        }
    }

    write_predict_outputs(cfg, &ids, &profiles, &s2_results)
}

fn write_predict_outputs(
    cfg: &PredictConfig,
    ids: &[String],
    profiles: &[MtxProfile],
    results: &[Stage2Result],
) -> Result<(), String> {
    let mode = match cfg.format.as_deref() {
        Some(f) => f.to_ascii_lowercase(),
        None => {
            let ext = cfg
                .output
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            match ext.as_str() {
                "ss2" => "ss2".to_string(),
                "horiz" => "horiz".to_string(),
                "tsv" | "txt" => "tsv".to_string(),
                _ => "dir".to_string(),
            }
        }
    };

    match mode.as_str() {
        "dir" => {
            fs::create_dir_all(&cfg.output).map_err(|e| {
                format!(
                    "Cannot create output directory '{}': {e}",
                    cfg.output.display()
                )
            })?;
            let mut seen = std::collections::HashMap::<String, usize>::new();
            for i in 0..profiles.len() {
                let base = sanitize_filename(&ids[i]);
                let cnt = seen.entry(base.clone()).or_insert(0);
                let stem = if *cnt == 0 {
                    base
                } else {
                    format!("{base}_{}", *cnt)
                };
                *cnt += 1;

                let ss2_text = format_ss2(&profiles[i].seq, &results[i]);
                let horiz_text = format_horiz(&profiles[i].seq, &results[i]);
                fs::write(cfg.output.join(format!("{stem}.ss2")), ss2_text)
                    .map_err(|e| format!("Failed writing .ss2 file: {e}"))?;
                fs::write(cfg.output.join(format!("{stem}.horiz")), horiz_text)
                    .map_err(|e| format!("Failed writing .horiz file: {e}"))?;
            }
        }
        "ss2" => {
            let f = File::create(&cfg.output)
                .map_err(|e| format!("Cannot create '{}': {e}", cfg.output.display()))?;
            let mut w = BufWriter::with_capacity(256 * 1024, f);
            for i in 0..profiles.len() {
                let _ = writeln!(w, ">{}", ids[i]);
                let txt = format_ss2(&profiles[i].seq, &results[i]);
                w.write_all(txt.as_bytes())
                    .map_err(|e| format!("Failed writing combined .ss2: {e}"))?;
            }
            w.flush().map_err(|e| format!("Failed flushing output: {e}"))?;
        }
        "horiz" => {
            let f = File::create(&cfg.output)
                .map_err(|e| format!("Cannot create '{}': {e}", cfg.output.display()))?;
            let mut w = BufWriter::with_capacity(256 * 1024, f);
            for i in 0..profiles.len() {
                let _ = writeln!(w, ">{}", ids[i]);
                let txt = format_horiz(&profiles[i].seq, &results[i]);
                w.write_all(txt.as_bytes())
                    .map_err(|e| format!("Failed writing combined .horiz: {e}"))?;
            }
            w.flush().map_err(|e| format!("Failed flushing output: {e}"))?;
        }
        "tsv" | "combined" => {
            let f = File::create(&cfg.output)
                .map_err(|e| format!("Cannot create '{}': {e}", cfg.output.display()))?;
            let mut w = BufWriter::with_capacity(256 * 1024, f);
            let _ = writeln!(w, "id\tlength\tsequence\tpred\tconf");
            let mut line = String::new();
            for i in 0..profiles.len() {
                line.clear();
                let seq = &profiles[i].seq;
                let r = &results[i];
                let _ = write!(line, "{}\t{}\t", ids[i], seq.len());
                for &b in seq {
                    line.push(b as char);
                }
                line.push('\t');
                for &b in &r.preds {
                    line.push(b as char);
                }
                line.push('\t');
                for &c in &r.conf {
                    let d = (10.0 * (c as f64) + (b'0' as f64)) as i32;
                    line.push(d.clamp(b'0' as i32, b'9' as i32) as u8 as char);
                }
                line.push('\n');
                w.write_all(line.as_bytes())
                    .map_err(|e| format!("Failed writing TSV output: {e}"))?;
            }
            w.flush().map_err(|e| format!("Failed flushing output: {e}"))?;
        }
        other => {
            return Err(format!(
                "Unknown --format '{other}' (expected dir|ss2|horiz|tsv)"
            ));
        }
    }
    Ok(())
}
