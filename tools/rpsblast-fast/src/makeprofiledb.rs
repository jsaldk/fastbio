//! Complete clean-room `makeprofiledb` implementation:
//! reads `.pn` lists of `.smp` (ASN.1 text) or ASCII `.pssm` files and writes
//! stock-compatible NCBI RPS databases (.pin/.phr/.psq/.rps/.aux/.loo/.freq/.psd/.psi).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::alphabet::AA_SIZE;
use crate::karlin::estimate_pssm_karlin_k;
use crate::matrix::matrix_karlin_params;
use crate::rpsdb::{write_rps_db, WriteDbParams, WriteProfile};
use crate::smp::{parse_pssm_file, scores_from_freq_ratios};

#[derive(Clone, Debug)]
pub struct MakeProfileDbOpts {
    pub in_list: String,
    pub out_prefix: Option<String>,
    pub title: Option<String>,
    pub dbtype: String,
    pub threshold: f64,
    pub scale: f64,
    pub gap_open: Option<i32>,
    pub gap_extend: Option<i32>,
    pub matrix: String,
    pub index: bool,
    pub num_threads: usize,
}

impl Default for MakeProfileDbOpts {
    fn default() -> Self {
        Self {
            in_list: String::new(),
            out_prefix: None,
            title: None,
            dbtype: "rps".to_string(),
            threshold: 9.82,
            scale: 100.0,
            gap_open: None,
            gap_extend: None,
            matrix: "BLOSUM62".to_string(),
            index: true,
            num_threads: 1,
        }
    }
}

pub fn run_makeprofiledb(opts: &MakeProfileDbOpts) -> Result<(), String> {
    if opts.in_list.is_empty() {
        return Err("missing required argument: -in <pssm_list.pn>".into());
    }
    let dbtype_low = opts.dbtype.to_ascii_lowercase();
    if !matches!(dbtype_low.as_str(), "rps" | "delta" | "cobalt") {
        return Err(format!(
            "invalid -dbtype '{}' (expected rps, delta, or cobalt)",
            opts.dbtype
        ));
    }

    let list_path = Path::new(&opts.in_list);
    let list_text = fs::read_to_string(list_path)
        .map_err(|e| format!("failed to read -in list '{}': {e}", opts.in_list))?;
    let base_dir = list_path.parent().unwrap_or_else(|| Path::new("."));

    let mut file_paths: Vec<PathBuf> = Vec::new();
    for tok in list_text.split_whitespace() {
        let p = Path::new(tok);
        let resolved = if p.is_absolute() || p.exists() {
            p.to_path_buf()
        } else {
            base_dir.join(p)
        };
        if !resolved.exists() {
            return Err(format!("PSSM file not found: {}", resolved.display()));
        }
        file_paths.push(resolved);
    }
    if file_paths.is_empty() {
        return Err(format!("no PSSM files listed in '{}'", opts.in_list));
    }

    let n = file_paths.len();
    let workers = opts.num_threads.max(1).min(n);

    // Parse all PSSMs in parallel while preserving exact input order
    let parsed_slots: Vec<std::sync::Mutex<Option<Result<crate::smp::ParsedPssm, String>>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);

    thread::scope(|s| {
        for _ in 0..workers {
            let paths = &file_paths;
            let slots = &parsed_slots;
            let counter = &next_idx;
            s.spawn(move || loop {
                let i = counter.fetch_add(1, Ordering::Relaxed);
                if i >= paths.len() {
                    break;
                }
                let r = parse_pssm_file(&paths[i]);
                *slots[i].lock().unwrap() = Some(r);
            });
        }
    });

    let mut parsed = Vec::with_capacity(n);
    for slot in parsed_slots {
        let r = slot.into_inner().unwrap().unwrap()?;
        parsed.push(r);
    }

    // Check duplicate IDs (matching stock makeprofiledb)
    let mut seen_ids = HashSet::with_capacity(n);
    for p in &parsed {
        let key = p.id.to_ascii_uppercase();
        if !seen_ids.insert(key) {
            return Err(format!("duplicate seq_id found in profile list: {}", p.id));
        }
    }

    // Resolve matrix, gap open/extend, scale factor (stock uses PSSM's embedded scores if present)
    let has_precomputed_scores = parsed.iter().all(|p| p.scores.is_some());
    let matrix_name = parsed[0]
        .matrix_name
        .clone()
        .unwrap_or_else(|| opts.matrix.to_ascii_uppercase());
    let base_params = matrix_karlin_params(&matrix_name, 11, 1);
    let gap_open = opts
        .gap_open
        .or(parsed[0].gap_open)
        .unwrap_or(base_params.default_gap_open);
    let gap_extend = opts
        .gap_extend
        .or(parsed[0].gap_extend)
        .unwrap_or(base_params.default_gap_extend);
    let scale_factor = if has_precomputed_scores {
        parsed[0].scaling_factor.unwrap_or(1.0)
    } else {
        opts.scale
    };
    let kparams = matrix_karlin_params(&matrix_name, gap_open, gap_extend);

    let mut profiles = Vec::with_capacity(n);
    for p in parsed {
        let len = p.seq_stdaa.len();
        let pssm = match p.scores {
            Some(sc) => sc,
            None => {
                let fr = p.freq_ratios.as_ref().ok_or_else(|| {
                    format!("profile '{}' has neither finalData.scores nor freqRatios", p.id)
                })?;
                scores_from_freq_ratios(
                    &p.seq_stdaa,
                    fr,
                    &matrix_name,
                    gap_open,
                    gap_extend,
                    scale_factor,
                )
            }
        };
        let freq_i32 = p.freq_ratios.map(|fr| {
            let mut out = vec![0i32; len * AA_SIZE];
            for (dst, &v) in out.iter_mut().zip(fr.iter()) {
                *dst = (v * 1_000_000_000.0).round() as i32;
            }
            out
        });
        let karlin_k = p
            .kappa
            .filter(|&k| k.is_finite() && k > 0.0)
            .unwrap_or_else(|| estimate_pssm_karlin_k(&pssm, len, scale_factor, &kparams));

        profiles.push(WriteProfile {
            id: p.id,
            title: p.title,
            seq_stdaa: p.seq_stdaa,
            pssm,
            freq_ratios: freq_i32,
            karlin_k,
        });
    }

    let out_prefix = opts.out_prefix.as_deref().unwrap_or(&opts.in_list);
    let title = opts.title.as_deref().unwrap_or(&opts.in_list);

    write_rps_db(
        &profiles,
        &WriteDbParams {
            out_prefix,
            title,
            matrix_name: &matrix_name,
            gap_open,
            gap_extend,
            scale_factor,
            threshold: opts.threshold,
            write_index: opts.index,
        },
    )
    .map_err(|e| format!("failed to write RPS DB '{out_prefix}': {e}"))?;

    Ok(())
}
