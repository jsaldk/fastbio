//! Deterministic multi-threaded CPU SIMD + dual CUDA 13/12 search engine.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::align::{
    banded_sw_traceback, deduplicate_hits_capped_threads, format_row, Alignment, OutCol,
    SwScoreResult, SwTask, UngappedHit,
};
use crate::cuda::{CudaAlnStats, CudaTbTask, GpuBackend};
use crate::db::TargetDb;
use crate::fasta::{load_fasta, soft_mask_low_complexity, SeqSet};
use crate::index::QuerySeedIndex;
use crate::scoring::{blosum62_32x32, KaParams, Sensitivity};
use crate::simd;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub query_path: PathBuf,
    pub db_arg: String,
    pub out_path: Option<PathBuf>,
    pub threads: usize,
    pub out_cols: Vec<OutCol>,
    pub evalue: f64,
    pub min_score: Option<f64>,
    pub max_target_seqs: usize,
    pub min_id: f64,
    pub min_qcov: f64,
    pub min_scov: f64,
    pub sensitivity: Sensitivity,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub mask_low_complexity: bool,
    pub comp_based_stats: bool,
    pub block_size_billions: f64,
    pub device: DeviceMode,
    pub gpu_id: i32,
    pub quiet: bool,
    pub verbose: bool,
}

pub struct SearchStats {
    pub num_queries: usize,
    pub num_targets: usize,
    pub num_hits: usize,
    pub backend: String,
    pub peak_vram_bytes: usize,
}

pub fn run_blastp(cfg: &SearchConfig) -> Result<SearchStats, String> {
    let t0 = Instant::now();
    let verbose = cfg.verbose || std::env::var("DIAMOND_FAST_VERBOSE").ok().as_deref() == Some("1");
    let threads = cfg.threads.max(1);

    // 1. Load queries and open target DB (zero-copy mmap for .dmnd).
    let mut queries = load_fasta(&cfg.query_path)?;
    if cfg.mask_low_complexity {
        soft_mask_low_complexity(&mut queries.seqs, &queries.offsets, &queries.lengths);
    }
    let db = TargetDb::open(&cfg.db_arg, cfg.mask_low_complexity)?;
    let t_load = t0.elapsed();

    // 2. Select backend (GPU via dlopen or CPU SIMD fallback).
    let gpu: Option<GpuBackend> = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(GpuBackend::load(cfg.gpu_id)?),
        DeviceMode::Auto => GpuBackend::load(cfg.gpu_id).ok(),
    };
    let backend_desc = match &gpu {
        Some(g) => format!("GPU ({}, {} SMs, {})", g.name, g.sm_count, g.lib_path),
        None => format!("CPU ({} SIMD, {}t)", simd::isa_name(), threads),
    };
    if !cfg.quiet && verbose {
        eprintln!(
            "[diamond-fast] backend={} queries={} targets={} db_letters={} load={:.3}s",
            backend_desc,
            queries.len(),
            db.num_seqs(),
            db.total_letters(),
            t_load.as_secs_f64()
        );
    }

    let mat32 = blosum62_32x32();
    let ka = KaParams::blosum62(cfg.gap_open, cfg.gap_extend);
    let shapes = cfg.sensitivity.shapes();
    let xdrop_ungap = cfg.sensitivity.xdrop_ungap();
    let ungapped_cutoff = cfg.sensitivity.ungapped_cutoff();
    let base_band = cfg.sensitivity.band_width();

    let need_cigar = cfg.out_cols.contains(&OutCol::Cigar);
    let need_seqs = cfg.out_cols.contains(&OutCol::Qseq) || cfg.out_cols.contains(&OutCol::Sseq);

    // Pre-upload targets to GPU once if using GPU.
    let t_up0 = Instant::now();
    if let Some(g) = &gpu {
        g.upload_targets(db.seqs_blob(), db.offsets(), db.lengths())?;
    }
    let t_upload = t_up0.elapsed();

    // Open output writer (file or stdout).
    let mut file_writer: Option<BufWriter<File>> = match &cfg.out_path {
        Some(p) => {
            let f = File::create(p)
                .map_err(|e| format!("failed to create output {}: {e}", p.display()))?;
            Some(BufWriter::with_capacity(4 * 1024 * 1024, f))
        }
        None => None,
    };
    let stdout = io::stdout();
    let mut stdout_writer = if file_writer.is_none() {
        Some(BufWriter::with_capacity(1024 * 1024, stdout.lock()))
    } else {
        None
    };

    // Process queries in L2-friendly batches (~1M residues or <= 4096 queries per batch).
    let max_batch_letters: usize = 1_000_000;
    let max_batch_queries: usize = 4096;
    let mut q_start = 0usize;
    let mut total_hits = 0usize;
    let mut acc_idx = 0.0f64;
    let mut acc_seed = 0.0f64;
    let mut acc_dedup = 0.0f64;
    let mut acc_sw = 0.0f64;
    let mut acc_tb = 0.0f64;

    while q_start < queries.len() {
        let mut q_end = q_start;
        let mut batch_letters = 0usize;
        while q_end < queries.len() && (q_end - q_start) < max_batch_queries {
            let l = queries.lengths[q_end] as usize;
            if q_end > q_start && batch_letters + l > max_batch_letters {
                break;
            }
            batch_letters += l;
            q_end += 1;
        }

        // Stage 0: Build multi-shape query seed index (Bloom + CSR + Hauser composition bias)
        let ts0 = Instant::now();
        let qidx = QuerySeedIndex::build(
            &queries,
            q_start,
            q_end,
            shapes,
            &mat32,
            cfg.comp_based_stats,
            threads,
        );
        acc_idx += ts0.elapsed().as_secs_f64();

        // Adaptive ungapped cutoff for small databases (short min_raw) vs standard large DBs.
        let batch_min_raw = (0..(q_end - q_start))
            .map(|lq| ka.min_raw_score(cfg.evalue, qidx.q_lengths[lq] as usize, db.total_letters()))
            .min()
            .unwrap_or(100);
        let eff_ungapped = ungapped_cutoff.min((batch_min_raw * 4 / 10).max(20));

        // Stage 1: Multi-shape seed lookup + ungapped X-drop extension
        let ts1 = Instant::now();
        let mut raw_hits: Vec<UngappedHit> = if let Some(g) = &gpu {
            g.upload_queries(&qidx, &mat32)?;
            let mut v = Vec::new();
            g.seed_ungapped(0, db.num_seqs() as u32, xdrop_ungap, eff_ungapped, &mut v)?;
            v
        } else {
            scan_targets_cpu(
                &qidx,
                &db,
                &mat32,
                xdrop_ungap,
                eff_ungapped,
                threads,
            )
        };
        let n_raw = raw_hits.len();
        acc_seed += ts1.elapsed().as_secs_f64();

        // Stage 1.5: Deterministic deduplication + top-M ungapped cap per query
        let ts2 = Instant::now();
        let cand_cap = cfg.sensitivity.max_sw_cands_per_query(cfg.max_target_seqs);
        let tasks = deduplicate_hits_capped_threads(&mut raw_hits, base_band, cand_cap, threads);
        let n_tasks = tasks.len();
        drop(raw_hits);
        acc_dedup += ts2.elapsed().as_secs_f64();
        if !cfg.quiet && verbose {
            eprintln!(
                "[diamond-fast] batch {}..{}: raw_hits={} sw_tasks={} eff_ungap={} cand_cap={}",
                q_start, q_end, n_raw, n_tasks, eff_ungapped, cand_cap
            );
        }

        // Stage 2: Exact banded affine-gap Smith-Waterman scoring (band_half <= 256 natively on GPU & CPU)
        let ts3 = Instant::now();
        let scores: Vec<SwScoreResult> = if let Some(g) = &gpu {
            let mut v = Vec::new();
            g.banded_sw(&tasks, cfg.gap_open, cfg.gap_extend, &mut v)?;
            v
        } else {
            banded_sw_cpu(&tasks, &qidx, &db, &mat32, cfg.gap_open, cfg.gap_extend, threads)
        };
        acc_sw += ts3.elapsed().as_secs_f64();

        // Stage 3: Group passing candidates by query, sort deterministically, run exact traceback
        let ts4 = Instant::now();
        let nq = q_end - q_start;
        let mut per_query_cands: Vec<Vec<(i32, i32, usize)>> = vec![Vec::new(); nq];

        // Compute minimum raw score threshold per local query.
        let min_raw: Vec<i32> = (0..nq)
            .map(|lq| {
                let qlen = qidx.q_lengths[lq] as usize;
                let e_min = if cfg.min_score.is_some() {
                    1
                } else {
                    ka.min_raw_score(cfg.evalue, qlen, db.total_letters())
                };
                let b_min = match cfg.min_score {
                    Some(ms) => ((ms * crate::scoring::LN2 + ka.ln_k) / ka.lambda).ceil() as i32,
                    None => 1,
                };
                e_min.max(b_min).max(1)
            })
            .collect();

        for (idx, (tk, res)) in tasks.iter().zip(scores.iter()).enumerate() {
            let lq = tk.qid as usize;
            if res.score >= min_raw[lq] {
                per_query_cands[lq].push((res.score, res.q_end, idx));
            }
        }
        drop(scores);

        // Sort each query's candidates deterministically by (-score, tid)
        for cands in &mut per_query_cands {
            cands.sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| tasks[a.2].tid.cmp(&tasks[b.2].tid))
            });
        }

        // Parallel exact traceback & formatting per query (GPU-accelerated when !cigar && !seqs!)
        let formatted_per_q = if let Some(g) = gpu.as_ref().filter(|_| !need_cigar && !need_seqs) {
            traceback_and_format_gpu(
                g,
                &queries,
                &qidx,
                q_start,
                &db,
                &tasks,
                &per_query_cands,
                &mat32,
                &ka,
                cfg,
            )?
        } else {
            traceback_and_format(
                &queries,
                &qidx,
                q_start,
                &db,
                &tasks,
                &per_query_cands,
                &mat32,
                &ka,
                cfg,
                need_cigar,
                need_seqs,
                threads,
            )
        };
        acc_tb += ts4.elapsed().as_secs_f64();

        for (nhits, text) in formatted_per_q {
            total_hits += nhits;
            if !text.is_empty() {
                if let Some(w) = file_writer.as_mut() {
                    w.write_all(text.as_bytes())
                        .map_err(|e| format!("output write error: {e}"))?;
                } else if let Some(w) = stdout_writer.as_mut() {
                    w.write_all(text.as_bytes())
                        .map_err(|e| format!("stdout write error: {e}"))?;
                }
            }
        }

        q_start = q_end;
    }

    if let Some(w) = file_writer.as_mut() {
        w.flush().map_err(|e| format!("output flush error: {e}"))?;
    }
    if let Some(w) = stdout_writer.as_mut() {
        w.flush().map_err(|e| format!("stdout flush error: {e}"))?;
    }

    let peak_vram_bytes = gpu.as_ref().map(|g| g.peak_bytes()).unwrap_or(0);
    if !cfg.quiet && verbose {
        eprintln!(
            "[diamond-fast] total={:.3}s (load={:.3}s up={:.3}s idx={:.3}s seed={:.3}s dedup={:.3}s sw={:.3}s tb={:.3}s) hits={} peak_vram={:.1}MB",
            t0.elapsed().as_secs_f64(),
            t_load.as_secs_f64(),
            t_upload.as_secs_f64(),
            acc_idx,
            acc_seed,
            acc_dedup,
            acc_sw,
            acc_tb,
            total_hits,
            peak_vram_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    Ok(SearchStats {
        num_queries: queries.len(),
        num_targets: db.num_seqs(),
        num_hits: total_hits,
        backend: backend_desc,
        peak_vram_bytes,
    })
}

fn scan_targets_cpu(
    qidx: &QuerySeedIndex,
    db: &TargetDb,
    mat32: &[i8; 32 * 32],
    xdrop_ungap: i32,
    ungapped_cutoff: i32,
    threads: usize,
) -> Vec<UngappedHit> {
    let n = db.num_seqs();
    if n == 0 {
        return Vec::new();
    }
    let t_seqs = db.seqs_blob();
    let t_offsets = db.offsets();
    let t_lengths = db.lengths();

    if threads <= 1 || n < 256 {
        let mut out = Vec::new();
        simd::scan_targets_range(
            qidx,
            t_seqs,
            t_offsets,
            t_lengths,
            0,
            n as u32,
            mat32,
            xdrop_ungap,
            ungapped_cutoff,
            &mut out,
        );
        return out;
    }

    let chunk = 512usize;
    let next = AtomicUsize::new(0);
    let per_thread: Vec<Vec<UngappedHit>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let next = &next;
                sc.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let lo = next.fetch_add(chunk, Ordering::Relaxed);
                        if lo >= n {
                            break;
                        }
                        let hi = (lo + chunk).min(n);
                        simd::scan_targets_range(
                            qidx,
                            t_seqs,
                            t_offsets,
                            t_lengths,
                            lo as u32,
                            hi as u32,
                            mat32,
                            xdrop_ungap,
                            ungapped_cutoff,
                            &mut local,
                        );
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total: usize = per_thread.iter().map(|v| v.len()).sum();
    let mut merged = Vec::with_capacity(total);
    for v in per_thread {
        merged.extend_from_slice(&v);
    }
    merged
}

fn banded_sw_cpu(
    tasks: &[SwTask],
    qidx: &QuerySeedIndex,
    db: &TargetDb,
    mat32: &[i8; 32 * 32],
    gap_open: i32,
    gap_extend: i32,
    threads: usize,
) -> Vec<SwScoreResult> {
    let n = tasks.len();
    let mut out = vec![SwScoreResult::default(); n];
    if n == 0 {
        return out;
    }
    let t_seqs = db.seqs_blob();
    let t_offsets = db.offsets();
    let t_lengths = db.lengths();

    if threads <= 1 || n < 64 {
        simd::banded_sw_batch(
            tasks,
            qidx,
            t_seqs,
            t_offsets,
            t_lengths,
            mat32,
            gap_open,
            gap_extend,
            &mut out,
        );
        return out;
    }

    let chunk = (n / (threads * 8)).clamp(16, 256);
    let next = AtomicUsize::new(0);
    // Disjoint chunks written into `out` via non-overlapping raw slices (safe: each chunk owned by 1 worker).
    let out_ptr = out.as_mut_ptr() as usize;
    std::thread::scope(|sc| {
        for _ in 0..threads {
            let next = &next;
            sc.spawn(move || loop {
                let lo = next.fetch_add(chunk, Ordering::Relaxed);
                if lo >= n {
                    break;
                }
                let hi = (lo + chunk).min(n);
                let slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_ptr as *mut SwScoreResult).add(lo),
                        hi - lo,
                    )
                };
                simd::banded_sw_batch(
                    &tasks[lo..hi],
                    qidx,
                    t_seqs,
                    t_offsets,
                    t_lengths,
                    mat32,
                    gap_open,
                    gap_extend,
                    slice,
                );
            });
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn traceback_and_format_gpu(
    gpu: &GpuBackend,
    queries: &SeqSet,
    qidx: &QuerySeedIndex,
    q_start: usize,
    db: &TargetDb,
    tasks: &[SwTask],
    per_query_cands: &[Vec<(i32, i32, usize)>],
    mat32: &[i8; 32 * 32],
    ka: &KaParams,
    cfg: &SearchConfig,
) -> Result<Vec<(usize, String)>, String> {
    let nq = per_query_cands.len();
    let max_k = if cfg.max_target_seqs == 0 {
        usize::MAX
    } else {
        cfg.max_target_seqs
    };
    let has_post_filters = cfg.min_id > 0.0 || cfg.min_qcov > 0.0 || cfg.min_scov > 0.0;

    let mut tb_tasks: Vec<CudaTbTask> = Vec::new();
    let mut q_ranges: Vec<(usize, usize)> = Vec::with_capacity(nq);
    for cands in per_query_cands {
        let start = tb_tasks.len();
        let take = if has_post_filters {
            cands.len()
        } else {
            cands.len().min(max_k)
        };
        for &(_sc, q_end_hint, tk_idx) in cands.iter().take(take) {
            let tk = tasks[tk_idx];
            tb_tasks.push(CudaTbTask {
                qid: tk.qid,
                tid: tk.tid,
                center_diag: tk.center_diag,
                band_half: tk.band_half,
                q_end_hint,
                pad: 0,
            });
        }
        q_ranges.push((start, tb_tasks.len()));
    }

    let mut tb_stats: Vec<CudaAlnStats> = Vec::new();
    gpu.banded_tb_stats(&tb_tasks, cfg.gap_open, cfg.gap_extend, &mut tb_stats)?;

    let mut host_scratch = Vec::new();
    let mut out = Vec::with_capacity(nq);
    for (lq, &(lo, hi)) in q_ranges.iter().enumerate().take(nq) {
        let gqid = q_start + lq;
        if lo == hi {
            out.push((0, String::new()));
            continue;
        }
        let qoff = qidx.q_offsets[lq] as usize;
        let qlen = qidx.q_lengths[lq] as usize;
        let qseq = &qidx.q_seqs[qoff..qoff + qlen];
        let qbias = &qidx.q_bias[qoff..qoff + qlen];
        let qid_str = queries.id_str(gqid);
        let qtitle_str = queries.title_str(gqid);

        let mut kept: Vec<Alignment> = Vec::with_capacity((hi - lo).min(max_k));
        for idx in lo..hi {
            if kept.len() >= max_k {
                break;
            }
            let tk = tb_tasks[idx];
            let tid = tk.tid as usize;
            let st = tb_stats[idx];
            let aln_opt = if st.valid != 0 {
                if st.raw_score <= 0 || st.aln_len == 0 {
                    None
                } else {
                    let bitscore = ka.bitscore(st.raw_score);
                    let evalue = ka.evalue(st.raw_score, qlen, db.total_letters());
                    let pident = (st.nident as f64) * 100.0 / (st.aln_len as f64);
                    Some(Alignment {
                        qid: gqid,
                        tid,
                        raw_score: st.raw_score,
                        bitscore,
                        evalue,
                        pident,
                        aln_len: st.aln_len,
                        nident: st.nident,
                        mismatch: st.mismatch,
                        gapopen: st.gapopen,
                        gaps: st.gaps,
                        positive: st.positive,
                        qstart: st.qstart,
                        qend: st.qend,
                        sstart: st.sstart,
                        send: st.send,
                        qlen: qlen as u32,
                        slen: db.lengths()[tid],
                        cigar: String::new(),
                        qseq: String::new(),
                        sseq: String::new(),
                    })
                }
            } else {
                banded_sw_traceback(
                    qseq,
                    qbias,
                    db.seq_slice(tid),
                    tk.center_diag,
                    tk.band_half,
                    if tk.q_end_hint >= 0 {
                        Some(tk.q_end_hint)
                    } else {
                        None
                    },
                    &mut host_scratch,
                    mat32,
                    ka,
                    db.total_letters(),
                    gqid,
                    tid,
                    false,
                    false,
                )
            };

            if let Some(aln) = aln_opt {
                if let Some(ms) = cfg.min_score {
                    if aln.bitscore < ms {
                        continue;
                    }
                } else if aln.evalue > cfg.evalue {
                    continue;
                }
                if aln.pident < cfg.min_id {
                    continue;
                }
                let qcov = (aln.qend - aln.qstart + 1) as f64 * 100.0 / (aln.qlen.max(1) as f64);
                if qcov < cfg.min_qcov {
                    continue;
                }
                let scov = (aln.send - aln.sstart + 1) as f64 * 100.0 / (aln.slen.max(1) as f64);
                if scov < cfg.min_scov {
                    continue;
                }
                kept.push(aln);
            }
        }
        let mut buf = String::with_capacity(kept.len() * 96);
        for aln in &kept {
            let sid = db.id_str(aln.tid);
            let stitle = db.title_str(aln.tid);
            format_row(aln, &cfg.out_cols, qid_str, sid, qtitle_str, stitle, &mut buf);
        }
        out.push((kept.len(), buf));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn traceback_and_format(
    queries: &SeqSet,
    qidx: &QuerySeedIndex,
    q_start: usize,
    db: &TargetDb,
    tasks: &[SwTask],
    per_query_cands: &[Vec<(i32, i32, usize)>],
    mat32: &[i8; 32 * 32],
    ka: &KaParams,
    cfg: &SearchConfig,
    need_cigar: bool,
    need_seqs: bool,
    threads: usize,
) -> Vec<(usize, String)> {
    let nq = per_query_cands.len();
    let process_one = |lq: usize, tb_scratch: &mut Vec<u8>| -> (usize, String) {
        let gqid = q_start + lq;
        let cands = &per_query_cands[lq];
        if cands.is_empty() {
            return (0, String::new());
        }
        let qoff = qidx.q_offsets[lq] as usize;
        let qlen = qidx.q_lengths[lq] as usize;
        let qseq = &qidx.q_seqs[qoff..qoff + qlen];
        let qbias = &qidx.q_bias[qoff..qoff + qlen];
        let qid_str = queries.id_str(gqid);
        let qtitle_str = queries.title_str(gqid);
        let max_k = if cfg.max_target_seqs == 0 {
            usize::MAX
        } else {
            cfg.max_target_seqs
        };

        let mut kept: Vec<Alignment> = Vec::with_capacity(cands.len().min(max_k));
        for &(_sc, q_end_hint, tk_idx) in cands {
            if kept.len() >= max_k {
                break;
            }
            let tk = tasks[tk_idx];
            let tid = tk.tid as usize;
            let tseq = db.seq_slice(tid);
            if let Some(aln) = banded_sw_traceback(
                qseq,
                qbias,
                tseq,
                tk.center_diag,
                tk.band_half,
                if q_end_hint >= 0 { Some(q_end_hint) } else { None },
                tb_scratch,
                mat32,
                ka,
                db.total_letters(),
                gqid,
                tid,
                need_cigar,
                need_seqs,
            ) {
                if let Some(ms) = cfg.min_score {
                    if aln.bitscore < ms {
                        continue;
                    }
                } else if aln.evalue > cfg.evalue {
                    continue;
                }
                if aln.pident < cfg.min_id {
                    continue;
                }
                let qcov = (aln.qend - aln.qstart + 1) as f64 * 100.0 / (aln.qlen.max(1) as f64);
                if qcov < cfg.min_qcov {
                    continue;
                }
                let scov = (aln.send - aln.sstart + 1) as f64 * 100.0 / (aln.slen.max(1) as f64);
                if scov < cfg.min_scov {
                    continue;
                }
                kept.push(aln);
            }
        }
        let mut buf = String::with_capacity(kept.len() * 96);
        for aln in &kept {
            let sid = db.id_str(aln.tid);
            let stitle = db.title_str(aln.tid);
            format_row(aln, &cfg.out_cols, qid_str, sid, qtitle_str, stitle, &mut buf);
        }
        (kept.len(), buf)
    };

    if threads <= 1 || nq < 8 {
        let mut scratch = Vec::new();
        return (0..nq).map(|lq| process_one(lq, &mut scratch)).collect();
    }

    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, String)> = vec![(0, String::new()); nq];
    let res_ptr = results.as_mut_ptr() as usize;
    std::thread::scope(|sc| {
        for _ in 0..threads.min(nq) {
            let next = &next;
            let process_one = &process_one;
            sc.spawn(move || {
                let mut scratch = Vec::new();
                loop {
                    let lq = next.fetch_add(1, Ordering::Relaxed);
                    if lq >= nq {
                        break;
                    }
                    let val = process_one(lq, &mut scratch);
                    unsafe {
                        *(res_ptr as *mut (usize, String)).add(lq) = val;
                    }
                }
            });
        }
    });
    results
}
