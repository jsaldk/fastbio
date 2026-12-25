use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::align::assemble_msa;
use crate::chain::{ChainWorkspace, PairFrag};
use crate::cli::{Config, DeviceMode, SeqMode};
use crate::conf::{pair_log_f_q16, ProbTables, ScoreMatrix, Q16_SCALE};
use crate::cuda::{CudaBackend, CudaPairJob, CudaScanParams};
use crate::fasta::{
    prepare_sequences, read_fasta, retranslate_alignment, write_aligned_fasta, write_block_stdout,
};
use crate::overlap::compute_overlap_weights;
use crate::simd::{resolve_simd_code, scan_pair_cpu, simd_name, PairScanScratch, RawFrag};

pub struct AlignStats {
    pub n_seqs: usize,
    pub n_pairs: usize,
    pub n_chained_frags: usize,
    pub aln_len: usize,
    pub backend: String,
    pub stage1_ms: f64,
    pub stage2_ms: f64,
    pub stage3_ms: f64,
    pub total_ms: f64,
}

fn build_pair_list(n_seqs: usize, stripe_neighbors: bool) -> Vec<(u32, u32)> {
    let mut pairs = Vec::new();
    if n_seqs < 2 {
        return pairs;
    }
    if stripe_neighbors {
        let stripe = ((n_seqs as f64).sqrt().ceil() as usize).max(2);
        for i in 0..n_seqs {
            let j_end = (i + 1 + stripe).min(n_seqs);
            for j in (i + 1)..j_end {
                pairs.push((i as u32, j as u32));
            }
        }
    } else {
        pairs.reserve(n_seqs * (n_seqs - 1) / 2);
        for i in 0..n_seqs {
            for j in (i + 1)..n_seqs {
                pairs.push((i as u32, j as u32));
            }
        }
    }
    pairs
}

fn load_matrix_and_probs(cfg: &Config) -> Result<(ScoreMatrix, ProbTables), String> {
    let is_dna = cfg.seq_mode == SeqMode::Dna;
    let default_max_frag = match cfg.max_frag_len {
        Some(m) => m,
        None => match cfg.sensitivity {
            0 => 32,
            2 => {
                if is_dna {
                    60
                } else {
                    50
                }
            }
            _ => 40,
        },
    };
    let req_max_frag = if let Some(g) = cfg.global_min_frag {
        if !is_dna && cfg.max_frag_len.is_none() {
            (g as usize).clamp(1, 100)
        } else {
            default_max_frag
        }
    } else {
        default_max_frag
    };

    if cfg.builtin_conf {
        let smat = if is_dna {
            ScoreMatrix::builtin_dna(cfg.score_add)
        } else {
            ScoreMatrix::builtin_protein(cfg.score_add)
        };
        let (probs, _) = ProbTables::compute_from_matrix(&smat, req_max_frag, is_dna);
        return Ok((smat, probs));
    }

    let conf_dir = cfg
        .conf_dir
        .as_deref()
        .ok_or_else(|| "missing <conf-directory>".to_string())?;
    if !conf_dir.is_dir() {
        return Err(format!(
            "configuration directory '{}' does not exist",
            conf_dir.display()
        ));
    }

    let mat_name = cfg.score_matrix_file.as_deref().unwrap_or(if is_dna {
        "dna_matrix.scr"
    } else {
        "BLOSUM.scr"
    });
    let prob_name = cfg.prob_table_file.as_deref().unwrap_or(if is_dna {
        "dna_diag_prob_100_exp_550000"
    } else {
        "BLOSUM.diag_prob_t10"
    });

    let mat_path = conf_dir.join(mat_name);
    let prob_path = conf_dir.join(prob_name);
    let smat = ScoreMatrix::load_file(&mat_path, cfg.score_add)?;
    let probs = ProbTables::load_file(&prob_path, req_max_frag, smat.max_single_score)?;
    Ok((smat, probs))
}

fn handle_compute_prob_table(cfg: &Config) -> Result<(), String> {
    let conf_dir = cfg
        .conf_dir
        .as_deref()
        .ok_or_else(|| "-C requires <conf-directory>".to_string())?;
    if !conf_dir.is_dir() {
        return Err(format!(
            "configuration directory '{}' does not exist",
            conf_dir.display()
        ));
    }
    let is_dna = cfg.seq_mode == SeqMode::Dna;
    let mat_name = cfg.score_matrix_file.as_deref().unwrap_or(if is_dna {
        "dna_matrix.scr"
    } else {
        "BLOSUM.scr"
    });
    let smat = ScoreMatrix::load_file(&conf_dir.join(mat_name), cfg.score_add)?;
    let max_len = cfg.max_frag_len.unwrap_or(100);
    let (_tbl, tail_probs) = ProbTables::compute_from_matrix(&smat, max_len, is_dna);
    let out_path = conf_dir.join("prob_table");
    ProbTables::write_prob_table_file(&out_path, &tail_probs)?;
    if cfg.debug_level > 0 {
        eprintln!(
            "DEBUG wrote computed probability table to {}",
            out_path.display()
        );
    }
    Ok(())
}

pub fn run(cfg: &Config) -> Result<(), String> {
    let t0 = Instant::now();

    if cfg.compute_prob_table {
        return handle_compute_prob_table(cfg);
    }

    let (smat, probs) = load_matrix_and_probs(cfg)?;
    let fasta_in = cfg
        .fasta_in
        .as_deref()
        .ok_or_else(|| "missing <fasta-file>".to_string())?;
    let records = read_fasta(fasta_in, cfg.max_seqs)?;
    let prepared = prepare_sequences(&records, cfg.seq_mode);

    let headers: Vec<String> = prepared.iter().map(|p| p.header.clone()).collect();
    let align_seqs: Vec<Vec<u8>> = prepared.iter().map(|p| p.align_seq.clone()).collect();
    let encoded_seqs: Vec<Vec<u8>> = align_seqs.iter().map(|s| smat.encode_seq(s)).collect();

    let n_seqs = align_seqs.len();
    let max_seq_len = align_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_seq_len > 65_500 {
        return Err(format!(
            "sequence length {max_seq_len} exceeds 16-bit coordinate limit (65500)"
        ));
    }

    let is_dna = cfg.seq_mode == SeqMode::Dna;
    let low_win_max = cfg.low_win_max.unwrap_or(4);
    let min_win_sum = if is_dna {
        match cfg.min_win_avg {
            Some(avg) => ((low_win_max as f64) * avg).round() as i32,
            None => 1, // forbid 4 consecutive DNA mismatches while allowing isolated SNPs
        }
    } else {
        let avg = cfg.min_win_avg.unwrap_or(4.0);
        ((low_win_max as f64) * avg).round() as i32
    };
    let r_thresh_q16 = (cfg.min_weight_thresh * Q16_SCALE).round() as i32;

    // Resolve execution backend (default --device cpu NEVER calls dlopen!)
    let simd_code = resolve_simd_code(cfg.simd);
    let mut cuda_backend: Option<CudaBackend> = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            let b = CudaBackend::try_load(cfg.gpu_id)?;
            Some(b)
        }
        DeviceMode::Auto => CudaBackend::try_load(cfg.gpu_id).ok(),
    };

    let backend_desc = if let Some(ref b) = cuda_backend {
        format!(
            "gpu ({} sm_{}{} via {})",
            b.device_name,
            b.cc_major,
            b.cc_minor,
            Path::new(&b.lib_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("cuda")
        )
    } else {
        format!("cpu ({}, {}t)", simd_name(simd_code), cfg.threads)
    };

    let pairs = build_pair_list(n_seqs, cfg.stripe_neighbors);
    let n_pairs = pairs.len();

    // Stage 1: All-pairs diagonal fragment scanning + optimal pairwise chaining
    let t1 = Instant::now();
    let mut all_frags: Vec<PairFrag> = if let Some(ref mut cuda) = cuda_backend {
        run_stage1_gpu(
            cuda,
            simd_code,
            &encoded_seqs,
            &pairs,
            &smat,
            &probs,
            cfg.min_frag_len,
            r_thresh_q16,
            low_win_max,
            min_win_sum,
            cfg.threads,
        )?
    } else {
        run_stage1_cpu(
            simd_code,
            &encoded_seqs,
            &pairs,
            &smat,
            &probs,
            cfg.min_frag_len,
            r_thresh_q16,
            low_win_max,
            min_win_sum,
            cfg.threads,
        )
    };
    let stage1_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // Stage 2: Overlap weight consistency rescoring (unless -o 1 fast mode)
    let t2 = Instant::now();
    if !cfg.skip_overlap_weights && n_seqs >= 3 && !all_frags.is_empty() {
        compute_overlap_weights(&mut all_frags, &encoded_seqs, &smat, &probs, cfg.threads);
    }
    let stage2_ms = t2.elapsed().as_secs_f64() * 1000.0;

    // Stage 3: Greedy acyclic consistency assembly & MSA rendering
    let t3 = Instant::now();
    let aligned_core = assemble_msa(
        &align_seqs,
        &encoded_seqs,
        &all_frags,
        &smat,
        &probs,
        cfg.min_frag_len,
        r_thresh_q16,
        cfg.suppress_unaligned_cols,
    )?;
    let stage3_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let final_rows = match cfg.seq_mode {
        SeqMode::TranslateFull | SeqMode::TranslateLongestOrf | SeqMode::TranslateOrfFrame
            if !cfg.output_aa_only =>
        {
            retranslate_alignment(&prepared, &aligned_core)
        }
        _ => aligned_core,
    };

    let aln_len = final_rows.first().map(|r| r.len()).unwrap_or(0);
    if let Some(ref out_path) = cfg.fasta_out {
        let wrap = if cfg.explicit_out_line_len {
            cfg.out_line_len
        } else {
            60
        };
        write_aligned_fasta(Some(out_path), &headers, &final_rows, wrap)?;
    } else if cfg.fasta_stdout {
        let wrap = if cfg.explicit_out_line_len {
            cfg.out_line_len
        } else {
            60
        };
        write_aligned_fasta(None, &headers, &final_rows, wrap)?;
    } else {
        let width = if cfg.explicit_out_line_len {
            cfg.out_line_len
        } else {
            50
        };
        write_block_stdout(&headers, &final_rows, width, cfg.seq_mode, cfg.output_aa_only)?;
    }

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if cfg.debug_level > 0 {
        let stats = AlignStats {
            n_seqs,
            n_pairs,
            n_chained_frags: all_frags.len(),
            aln_len,
            backend: backend_desc,
            stage1_ms,
            stage2_ms,
            stage3_ms,
            total_ms,
        };
        eprintln!(
            "DEBUG dialignt-fast: backend={} seqs={} pairs={} frags={} aln_len={} stage1={:.2}ms stage2={:.2}ms stage3={:.2}ms total={:.2}ms",
            stats.backend,
            stats.n_seqs,
            stats.n_pairs,
            stats.n_chained_frags,
            stats.aln_len,
            stats.stage1_ms,
            stats.stage2_ms,
            stats.stage3_ms,
            stats.total_ms
        );
    }

    Ok(())
}

struct MinScoreCache {
    entries: Vec<(i32, Vec<i32>)>,
    next_evict: usize,
}

impl MinScoreCache {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(16),
            next_evict: 0,
        }
    }

    #[inline]
    fn get_or_compute(
        &mut self,
        probs: &ProbTables,
        min_frag_len: usize,
        max_single_score: i32,
        log_f: i32,
        r_thresh_q16: i32,
    ) -> &[i32] {
        for i in 0..self.entries.len() {
            if self.entries[i].0 == log_f {
                return &self.entries[i].1;
            }
        }
        if self.entries.len() < 16 {
            let mut v = Vec::new();
            probs.compute_min_score_for_len_into(
                min_frag_len,
                max_single_score,
                log_f,
                r_thresh_q16,
                &mut v,
            );
            self.entries.push((log_f, v));
            return &self.entries.last().unwrap().1;
        }
        let slot = self.next_evict;
        self.next_evict = (self.next_evict + 1) & 15;
        let entry = &mut self.entries[slot];
        entry.0 = log_f;
        probs.compute_min_score_for_len_into(
            min_frag_len,
            max_single_score,
            log_f,
            r_thresh_q16,
            &mut entry.1,
        );
        &entry.1
    }
}

#[allow(clippy::too_many_arguments)]
fn run_stage1_cpu(
    simd_code: i32,
    encoded_seqs: &[Vec<u8>],
    pairs: &[(u32, u32)],
    smat: &ScoreMatrix,
    probs: &ProbTables,
    min_frag_len: usize,
    r_thresh_q16: i32,
    low_win_max: i32,
    min_win_sum: i32,
    threads: usize,
) -> Vec<PairFrag> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let max_seq_len = encoded_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    let n_workers = threads.max(1).min(pairs.len());

    if n_workers == 1 {
        let mut scratch = PairScanScratch::new(max_seq_len);
        let mut chain_ws = ChainWorkspace::new(max_seq_len);
        let mut out = Vec::with_capacity(pairs.len() * 12);
        let mut ms_cache = MinScoreCache::new();

        for &(si, sj) in pairs {
            let sa = &encoded_seqs[si as usize];
            let sb = &encoded_seqs[sj as usize];
            let log_f = pair_log_f_q16(sa.len(), sb.len());
            let min_score_len = ms_cache.get_or_compute(
                probs,
                min_frag_len,
                smat.max_single_score,
                log_f,
                r_thresh_q16,
            );
            let raw = scan_pair_cpu(
                simd_code,
                sa,
                sb,
                smat,
                probs,
                min_score_len,
                min_frag_len,
                log_f,
                r_thresh_q16,
                low_win_max,
                min_win_sum,
                &mut scratch,
            );
            chain_ws.chain_pair(si, sj, sb.len(), raw, &mut out);
        }
        return out;
    }

    // Dynamic chunked work-stealing across `n_workers` writing directly into chunk-indexed slots
    // (zero per-pair heap allocations and zero final sort).
    let next_chunk = AtomicUsize::new(0);
    let chunk_size = (pairs.len() / (n_workers * 8)).clamp(1, 32);
    let n_pairs = pairs.len();
    let total_chunks = n_pairs.div_ceil(chunk_size);
    let chunk_slots: Vec<std::sync::Mutex<Vec<PairFrag>>> =
        (0..total_chunks).map(|_| std::sync::Mutex::new(Vec::new())).collect();

    std::thread::scope(|scope| {
        for _ in 0..n_workers {
            let next_ref = &next_chunk;
            let slots_ref = &chunk_slots;
            scope.spawn(move || {
                let mut scratch = PairScanScratch::new(max_seq_len);
                let mut chain_ws = ChainWorkspace::new(max_seq_len);
                let mut ms_cache = MinScoreCache::new();
                let mut local = Vec::with_capacity(chunk_size * 12);

                loop {
                    let cid = next_ref.fetch_add(1, Ordering::Relaxed);
                    if cid >= total_chunks {
                        break;
                    }
                    let lo = cid * chunk_size;
                    let hi = (lo + chunk_size).min(n_pairs);
                    local.clear();
                    for &(si, sj) in &pairs[lo..hi] {
                        let sa = &encoded_seqs[si as usize];
                        let sb = &encoded_seqs[sj as usize];
                        let log_f = pair_log_f_q16(sa.len(), sb.len());
                        let min_score_len = ms_cache.get_or_compute(
                            probs,
                            min_frag_len,
                            smat.max_single_score,
                            log_f,
                            r_thresh_q16,
                        );
                        let raw = scan_pair_cpu(
                            simd_code,
                            sa,
                            sb,
                            smat,
                            probs,
                            min_score_len,
                            min_frag_len,
                            log_f,
                            r_thresh_q16,
                            low_win_max,
                            min_win_sum,
                            &mut scratch,
                        );
                        chain_ws.chain_pair(si, sj, sb.len(), raw, &mut local);
                    }
                    if !local.is_empty() {
                        let mut dst = slots_ref[cid].lock().unwrap();
                        std::mem::swap(&mut *dst, &mut local);
                    }
                }
            });
        }
    });

    // Deterministic flatten in canonical chunk order
    let mut total_frags = 0usize;
    let mut chunks: Vec<Vec<PairFrag>> = Vec::with_capacity(total_chunks);
    for m in chunk_slots {
        let v = m.into_inner().unwrap();
        total_frags += v.len();
        chunks.push(v);
    }
    let mut out = Vec::with_capacity(total_frags);
    for v in chunks {
        out.extend(v);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_stage1_gpu(
    cuda: &mut CudaBackend,
    simd_code: i32,
    encoded_seqs: &[Vec<u8>],
    pairs: &[(u32, u32)],
    smat: &ScoreMatrix,
    probs: &ProbTables,
    min_frag_len: usize,
    r_thresh_q16: i32,
    low_win_max: i32,
    min_win_sum: i32,
    threads: usize,
) -> Result<Vec<PairFrag>, String> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }

    // Upload static tables and concatenated encoded sequences once
    cuda.upload_tables(&smat.mat_32x32, &probs.neg_ln_p_q16, &probs.corr_lut_q16)?;

    let total_len: usize = encoded_seqs.iter().map(|s| s.len()).sum();
    let mut seq_concat = Vec::with_capacity(total_len);
    let mut seq_offsets = Vec::with_capacity(encoded_seqs.len());
    let mut seq_lens = Vec::with_capacity(encoded_seqs.len());
    for s in encoded_seqs {
        seq_offsets.push(seq_concat.len() as u64);
        seq_lens.push(s.len() as u32);
        seq_concat.extend_from_slice(s);
    }
    cuda.upload_seqs(&seq_concat, &seq_offsets, &seq_lens)?;

    let params = CudaScanParams {
        min_len: min_frag_len as i32,
        max_frag_len: probs.max_frag_len as i32,
        score_stride: probs.score_stride as i32,
        max_single_score: smat.max_single_score,
        r_thresh_q16,
        low_win_max,
        min_win_sum,
        is_dna_id: if smat.is_dna_identity { 1 } else { 0 },
    };

    // Fixed-budget VRAM batching: 4096 pairs * 2048 frags * 12 bytes = ~96 MiB peak VRAM
    const BATCH_PAIRS: usize = 4096;
    const MAX_FRAGS_PER_PAIR: u32 = 2048;

    let max_seq_len = encoded_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out_frags = vec![
        RawFrag {
            pos_a: 0,
            pos_b: 0,
            len: 0,
            raw_score: 0,
            weight_q16: 0,
        };
        BATCH_PAIRS * (MAX_FRAGS_PER_PAIR as usize)
    ];
    let mut out_counts = vec![0u32; BATCH_PAIRS];
    let mut out_overflow = vec![0u8; BATCH_PAIRS];
    let mut jobs = Vec::with_capacity(BATCH_PAIRS);

    let mut all_chained = Vec::with_capacity(pairs.len() * 12);
    let n_workers = threads.max(1);

    for batch in pairs.chunks(BATCH_PAIRS) {
        let b_len = batch.len();
        jobs.clear();
        for &(si, sj) in batch {
            let log_f = pair_log_f_q16(encoded_seqs[si as usize].len(), encoded_seqs[sj as usize].len());
            jobs.push(CudaPairJob {
                seq_i: si,
                seq_j: sj,
                log_f_q16: log_f,
                _pad: 0,
            });
        }

        cuda.scan_pairs(
            &jobs,
            &params,
            MAX_FRAGS_PER_PAIR,
            &mut out_frags[..b_len * (MAX_FRAGS_PER_PAIR as usize)],
            &mut out_counts[..b_len],
            &mut out_overflow[..b_len],
        )?;

        // Chain the batch in parallel across CPU workers (with exact CPU fallback for any rare overflow pair)
        if n_workers == 1 {
            let mut chain_ws = ChainWorkspace::new(max_seq_len);
            let mut scratch = PairScanScratch::new(max_seq_len);
            for idx in 0..b_len {
                let (si, sj) = batch[idx];
                let sb_len = encoded_seqs[sj as usize].len();
                if out_overflow[idx] != 0 {
                    let sa = &encoded_seqs[si as usize];
                    let sb = &encoded_seqs[sj as usize];
                    let log_f = jobs[idx].log_f_q16;
                    let min_sc = probs.compute_min_score_for_len(
                        min_frag_len,
                        smat.max_single_score,
                        log_f,
                        r_thresh_q16,
                    );
                    let raw = scan_pair_cpu(
                        simd_code,
                        sa,
                        sb,
                        smat,
                        probs,
                        &min_sc,
                        min_frag_len,
                        log_f,
                        r_thresh_q16,
                        low_win_max,
                        min_win_sum,
                        &mut scratch,
                    );
                    chain_ws.chain_pair(si, sj, sb_len, raw, &mut all_chained);
                } else {
                    let cnt = out_counts[idx] as usize;
                    let base = idx * (MAX_FRAGS_PER_PAIR as usize);
                    chain_ws.chain_pair(si, sj, sb_len, &out_frags[base..base + cnt], &mut all_chained);
                }
            }
        } else {
            let w_cnt = n_workers.min(b_len);
            let per_w = b_len.div_ceil(w_cnt);
            let mut partials: Vec<Vec<PairFrag>> = vec![Vec::new(); w_cnt];
            let out_frags_ref = &out_frags;
            let out_counts_ref = &out_counts;
            let out_overflow_ref = &out_overflow;
            let jobs_ref = &jobs;

            std::thread::scope(|scope| {
                for (wid, slot) in partials.iter_mut().enumerate() {
                    let lo = wid * per_w;
                    let hi = (lo + per_w).min(b_len);
                    if lo >= hi {
                        continue;
                    }
                    scope.spawn(move || {
                        let mut chain_ws = ChainWorkspace::new(max_seq_len);
                        let mut scratch = PairScanScratch::new(max_seq_len);
                        for idx in lo..hi {
                            let (si, sj) = batch[idx];
                            let sb_len = encoded_seqs[sj as usize].len();
                            if out_overflow_ref[idx] != 0 {
                                let sa = &encoded_seqs[si as usize];
                                let sb = &encoded_seqs[sj as usize];
                                let log_f = jobs_ref[idx].log_f_q16;
                                let min_sc = probs.compute_min_score_for_len(
                                    min_frag_len,
                                    smat.max_single_score,
                                    log_f,
                                    r_thresh_q16,
                                );
                                let raw = scan_pair_cpu(
                                    simd_code,
                                    sa,
                                    sb,
                                    smat,
                                    probs,
                                    &min_sc,
                                    min_frag_len,
                                    log_f,
                                    r_thresh_q16,
                                    low_win_max,
                                    min_win_sum,
                                    &mut scratch,
                                );
                                chain_ws.chain_pair(si, sj, sb_len, raw, slot);
                            } else {
                                let cnt = out_counts_ref[idx] as usize;
                                let base = idx * (MAX_FRAGS_PER_PAIR as usize);
                                chain_ws.chain_pair(
                                    si,
                                    sj,
                                    sb_len,
                                    &out_frags_ref[base..base + cnt],
                                    slot,
                                );
                            }
                        }
                    });
                }
            });
            for p in partials {
                all_chained.extend(p);
            }
        }
    }

    Ok(all_chained)
}
