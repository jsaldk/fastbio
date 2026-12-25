//! Deterministic multi-threaded CPU SIMD & opt-in dual CUDA 13/12 search engine.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::align::{traceback_banded_sw, traceback_sw};
use crate::cli::{Config, DeviceMode, OutputFormat, Program, StrandMode};
use crate::cuda::{CudaBackend, CudaBandedTask};
use crate::fasta::{load_fasta, SeqDb};
use crate::fasta_heur::{
    fasta_band_half, fasta_score_target, fasta_seed_target, FastaDiagScore, FastaScratch,
    QueryKtupIndex,
};
use crate::matrix::{reverse_complement, SeqKind};
use crate::output::{write_footer, write_header, write_query_results, ScoredHit};
use crate::simd::{SwProfile, SwWorkspace};
use crate::stats::ScoreStatsModel;

/// Target database packed in length-sorted order for warp-coalesced GPU scoring,
/// with exact reverse mapping back to original database indices.
struct SortedTargets {
    concat: Vec<u8>,
    offsets: Vec<u64>,
    lens: Vec<u32>,
    sorted_to_orig: Vec<usize>,
}

impl SortedTargets {
    fn from_db(db: &SeqDb) -> Self {
        let n = db.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| db.lens[a].cmp(&db.lens[b]).then(a.cmp(&b)));

        let mut concat = Vec::with_capacity(db.concat.len());
        let mut offsets = Vec::with_capacity(n);
        let mut lens = Vec::with_capacity(n);
        for &orig in &order {
            offsets.push(concat.len() as u64);
            let s = db.seq(orig);
            concat.extend_from_slice(s);
            lens.push(s.len() as u32);
        }
        Self {
            concat,
            offsets,
            lens,
            sorted_to_orig: order,
        }
    }
}

pub fn run(cfg: &Config) -> Result<(), String> {
    let kind = if cfg.is_dna {
        SeqKind::Dna
    } else {
        SeqKind::Protein
    };
    let q_db = load_fasta(&cfg.query_path, kind)?;
    if q_db.is_empty() {
        return Err(format!("no sequences found in query file '{}'", cfg.query_path));
    }
    let t_db = load_fasta(&cfg.library_path, kind)?;
    if t_db.is_empty() {
        return Err(format!(
            "no sequences found in library file '{}'",
            cfg.library_path
        ));
    }

    // Strict zero-CUDA-touch guarantee in default `--device cpu` mode!
    let mut gpu: Option<CudaBackend> = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            let mut b = CudaBackend::try_load(cfg.gpu_id)?;
            b.set_matrix(&cfg.matrix.scores, cfg.matrix.alpha_size)?;
            Some(b)
        }
        DeviceMode::Auto => match CudaBackend::try_load(cfg.gpu_id) {
            Ok(mut b) => {
                if b.set_matrix(&cfg.matrix.scores, cfg.matrix.alpha_size).is_ok() {
                    Some(b)
                } else {
                    None
                }
            }
            Err(_) => None,
        },
    };

    let simd_id = cfg.simd.resolve();

    let mut out_writer: Box<dyn Write> = match &cfg.out_path {
        Some(p) => {
            let f = File::create(p).map_err(|e| format!("cannot create output '{p}': {e}"))?;
            Box::new(BufWriter::new(f))
        }
        None => Box::new(BufWriter::new(io::stdout())),
    };

    write_header(&mut out_writer, cfg)?;

    let sorted_gpu_targets = if let Some(ref mut backend) = gpu {
        let st = SortedTargets::from_db(&t_db);
        backend.upload_targets(&st.concat, &st.offsets, &st.lens)?;
        Some(st)
    } else {
        None
    };

    match cfg.program {
        Program::Ssearch => {
            run_ssearch(
                cfg,
                &q_db,
                &t_db,
                simd_id,
                gpu.as_mut(),
                sorted_gpu_targets.as_ref(),
                &mut out_writer,
            )?;
        }
        Program::Fasta => {
            run_fasta(
                cfg,
                &q_db,
                &t_db,
                gpu.as_mut(),
                sorted_gpu_targets.as_ref(),
                &mut out_writer,
            )?;
        }
    }

    write_footer(&mut out_writer, cfg, &q_db, &t_db)?;
    out_writer.flush().map_err(|e| e.to_string())?;
    Ok(())
}

struct QueryJob {
    orig_q_idx: usize,
    is_revcomp: bool,
    seq: Vec<u8>,
}

fn build_query_jobs(cfg: &Config, q_db: &SeqDb) -> Vec<QueryJob> {
    let mut jobs = Vec::new();
    for qi in 0..q_db.len() {
        let s = q_db.seq(qi);
        if cfg.is_dna {
            match cfg.strand {
                StrandMode::Both => {
                    jobs.push(QueryJob {
                        orig_q_idx: qi,
                        is_revcomp: false,
                        seq: s.to_vec(),
                    });
                    jobs.push(QueryJob {
                        orig_q_idx: qi,
                        is_revcomp: true,
                        seq: reverse_complement(s),
                    });
                }
                StrandMode::ForwardOnly => {
                    jobs.push(QueryJob {
                        orig_q_idx: qi,
                        is_revcomp: false,
                        seq: s.to_vec(),
                    });
                }
                StrandMode::ReverseOnly => {
                    jobs.push(QueryJob {
                        orig_q_idx: qi,
                        is_revcomp: true,
                        seq: reverse_complement(s),
                    });
                }
            }
        } else {
            jobs.push(QueryJob {
                orig_q_idx: qi,
                is_revcomp: false,
                seq: s.to_vec(),
            });
        }
    }
    jobs
}

#[allow(clippy::too_many_arguments)]
fn run_ssearch(
    cfg: &Config,
    q_db: &SeqDb,
    t_db: &SeqDb,
    simd_id: i32,
    mut gpu: Option<&mut CudaBackend>,
    sorted_targets: Option<&SortedTargets>,
    out: &mut impl Write,
) -> Result<(), String> {
    let n_targets = t_db.len();
    let jobs = build_query_jobs(cfg, q_db);
    let n_jobs = jobs.len();

    // Compute exact SW scores for all (job, target) pairs -> row-major [job * n_targets + orig_t]
    let mut all_scores = vec![0i32; n_jobs * n_targets];

    if let (Some(backend), Some(st)) = (gpu.as_mut(), sorted_targets) {
        // Batch queries on GPU (bounding score buffer to <= 128 MB per launch)
        let max_pairs_per_batch = (32 * 1024 * 1024).max(n_targets);
        let jobs_per_batch = (max_pairs_per_batch / n_targets).max(1);
        let mut batch_start = 0usize;
        while batch_start < n_jobs {
            let batch_end = (batch_start + jobs_per_batch).min(n_jobs);
            let b_jobs = &jobs[batch_start..batch_end];
            let mut q_concat = Vec::new();
            let mut q_offsets = Vec::with_capacity(b_jobs.len());
            let mut q_lens = Vec::with_capacity(b_jobs.len());
            for j in b_jobs {
                q_offsets.push(q_concat.len() as u64);
                q_concat.extend_from_slice(&j.seq);
                q_lens.push(j.seq.len() as u32);
            }
            let mut sorted_scores = vec![0i32; b_jobs.len() * n_targets];
            backend.score_queries(
                &q_concat,
                &q_offsets,
                &q_lens,
                cfg.gap_first,
                cfg.gap_ext,
                &mut sorted_scores,
            )?;
            // Scatter back into exact original target order
            for (bj, j_idx) in (batch_start..batch_end).enumerate() {
                let src = &sorted_scores[bj * n_targets..(bj + 1) * n_targets];
                let dst = &mut all_scores[j_idx * n_targets..(j_idx + 1) * n_targets];
                for (sorted_i, &sc) in src.iter().enumerate() {
                    dst[st.sorted_to_orig[sorted_i]] = sc;
                }
            }
            batch_start = batch_end;
        }
    } else {
        // CPU multi-threaded Farrar striped SIMD with lock-free dynamic work stealing
        // across (job, 64-target tile) pairs in a single persistent thread scope.
        // Reuses one 64-byte aligned workspace per worker thread and eliminates
        // per-query thread spawn/join barriers.
        let n_threads = cfg.threads.max(1);
        let tile: usize = 64;
        let mut profiles: Vec<SwProfile> = Vec::with_capacity(n_jobs);
        let mut max_ws_bytes = 64usize;
        for job in &jobs {
            let prof = SwProfile::new(
                &job.seq,
                &cfg.matrix.scores,
                cfg.matrix.alpha_size,
                cfg.gap_first,
                cfg.gap_ext,
                simd_id,
            )
            .ok_or_else(|| "failed to build striped SIMD profile".to_string())?;
            max_ws_bytes = max_ws_bytes.max(prof.ws_bytes());
            profiles.push(prof);
        }

        if n_threads == 1 || (n_jobs * n_targets) <= tile {
            let mut ws = SwWorkspace::new(max_ws_bytes)
                .ok_or_else(|| "failed to allocate SW workspace".to_string())?;
            for (j_idx, prof) in profiles.iter().enumerate() {
                let dst = &mut all_scores[j_idx * n_targets..(j_idx + 1) * n_targets];
                prof.score_batch_ws(&t_db.concat, &t_db.offsets, &t_db.lens, dst, &mut ws);
            }
        } else {
            let n_tiles = n_targets.div_ceil(tile);
            let total_tasks = n_jobs * n_tiles;
            let next_task = AtomicUsize::new(0);
            let workers = n_threads.min(total_tasks);
            let all_ptr = all_scores.as_mut_ptr() as usize;
            let profiles_ref = &profiles;
            let next_ref = &next_task;
            let t_concat = &t_db.concat;
            let t_offsets = &t_db.offsets;
            let t_lens = &t_db.lens;
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(move || {
                        let mut ws = SwWorkspace::new(max_ws_bytes)
                            .expect("failed to allocate SW workspace");
                        loop {
                            let task_id = next_ref.fetch_add(1, Ordering::Relaxed);
                            if task_id >= total_tasks {
                                break;
                            }
                            let j_idx = task_id / n_tiles;
                            let tid = task_id % n_tiles;
                            let start = tid * tile;
                            let end = (start + tile).min(n_targets);
                            let len = end - start;
                            // Safety: each (j_idx, start..end) range is strictly disjoint across threads.
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (all_ptr as *mut i32).add(j_idx * n_targets + start),
                                    len,
                                )
                            };
                            profiles_ref[j_idx].score_batch_ws(
                                t_concat,
                                &t_offsets[start..end],
                                &t_lens[start..end],
                                slice,
                                &mut ws,
                            );
                        }
                    });
                }
            });
        }
    }

    // Group jobs back per query (handling both strands for DNA), fit stats, traceback top hits, emit
    let mut job_cursor = 0usize;
    for qi in 0..q_db.len() {
        let mut strand_jobs: Vec<usize> = Vec::new();
        while job_cursor < n_jobs && jobs[job_cursor].orig_q_idx == qi {
            strand_jobs.push(job_cursor);
            job_cursor += 1;
        }

        // Pool all target scores across strands for stats fitting
        let mut stats_scores = Vec::with_capacity(strand_jobs.len() * n_targets);
        let mut stats_lens = Vec::with_capacity(strand_jobs.len() * n_targets);
        for &ji in &strand_jobs {
            stats_scores.extend_from_slice(&all_scores[ji * n_targets..(ji + 1) * n_targets]);
            stats_lens.extend_from_slice(&t_db.lens);
        }
        let stats = ScoreStatsModel::fit(
            &stats_scores,
            &stats_lens,
            q_db.lens[qi] as usize,
            &cfg.matrix,
            cfg.stats_mode,
            n_targets,
        );

        let mut hits: Vec<ScoredHit> = Vec::new();
        for &ji in &strand_jobs {
            let is_rc = jobs[ji].is_revcomp;
            let row = &all_scores[ji * n_targets..(ji + 1) * n_targets];
            for (ti, &sc) in row.iter().enumerate() {
                if sc <= 0 {
                    continue;
                }
                let (z, bits, ev) = stats.evaluate(sc, t_db.lens[ti]);
                if ev <= cfg.evalue_cutoff {
                    hits.push(ScoredHit {
                        target_idx: ti,
                        is_revcomp: is_rc,
                        initn: sc,
                        init1: sc,
                        opt: sc,
                        best_d: 0,
                        z_score: z,
                        bits,
                        evalue: ev,
                        aln: None,
                    });
                }
            }
        }

        sort_hits_deterministic(&mut hits);
        let keep_scores = hits.len().min(cfg.max_scores);
        hits.truncate(keep_scores);

        let need_aln = match cfg.out_fmt {
            OutputFormat::BlastTab | OutputFormat::BlastTabC | OutputFormat::SummaryTab => {
                hits.len()
            }
            OutputFormat::Classic | OutputFormat::Machine10 => hits.len().min(cfg.max_alns),
        };

        // Compute exact Gotoh alignments for top hits (parallelized across threads when beneficial)
        let q_fwd = q_db.seq(qi);
        let q_rc = if cfg.is_dna && strand_jobs.iter().any(|&ji| jobs[ji].is_revcomp) {
            Some(reverse_complement(q_fwd))
        } else {
            None
        };
        let aln_threads = if gpu.is_some() && cfg.threads == 1 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
        } else {
            cfg.threads.max(1)
        }
        .min(need_aln);
        if aln_threads <= 1 {
            for h in &mut hits[..need_aln] {
                let q_seq = if h.is_revcomp {
                    q_rc.as_deref().unwrap_or(q_fwd)
                } else {
                    q_fwd
                };
                let t_seq = t_db.seq(h.target_idx);
                h.aln = Some(traceback_sw(
                    q_seq,
                    t_seq,
                    &cfg.matrix,
                    cfg.gap_first,
                    cfg.gap_ext,
                ));
            }
        } else {
            let next_hit = AtomicUsize::new(0);
            let hits_ptr = hits.as_mut_ptr() as usize;
            let q_rc_ref = q_rc.as_deref();
            std::thread::scope(|s| {
                for _ in 0..aln_threads {
                    let next_ref = &next_hit;
                    s.spawn(move || loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= need_aln {
                            break;
                        }
                        let h = unsafe { &mut *(hits_ptr as *mut ScoredHit).add(idx) };
                        let q_seq = if h.is_revcomp {
                            q_rc_ref.unwrap_or(q_fwd)
                        } else {
                            q_fwd
                        };
                        let t_seq = t_db.seq(h.target_idx);
                        h.aln = Some(traceback_sw(
                            q_seq,
                            t_seq,
                            &cfg.matrix,
                            cfg.gap_first,
                            cfg.gap_ext,
                        ));
                    });
                }
            });
        }

        write_query_results(out, cfg, qi, q_db, t_db, &stats, &hits)?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_fasta(
    cfg: &Config,
    q_db: &SeqDb,
    t_db: &SeqDb,
    mut gpu: Option<&mut CudaBackend>,
    sorted_targets: Option<&SortedTargets>,
    out: &mut impl Write,
) -> Result<(), String> {
    let kind = if cfg.is_dna {
        SeqKind::Dna
    } else {
        SeqKind::Protein
    };
    let n_targets = t_db.len();
    let jobs = build_query_jobs(cfg, q_db);
    let n_jobs = jobs.len();
    let band_half = fasta_band_half(cfg.is_dna, cfg.ktup);
    let opt_cut = if cfg.is_dna {
        40
    } else if cfg.matrix.max_score >= 15 {
        32
    } else {
        22
    };

    // Build orig -> sorted mapping if GPU is active
    let orig_to_sorted: Vec<u32> = if let Some(st) = sorted_targets {
        let mut m = vec![0u32; n_targets];
        for (si, &orig) in st.sorted_to_orig.iter().enumerate() {
            m[orig] = si as u32;
        }
        m
    } else {
        Vec::new()
    };

    let n_threads = cfg.threads.max(1);

    // Build all QueryKtupIndex up front so CPU multi-threading can run a single
    // persistent thread scope across all (job, tile) pairs while reusing one
    // FastaScratch per worker thread.
    let q_indices: Vec<QueryKtupIndex> = jobs
        .iter()
        .map(|job| QueryKtupIndex::build(&job.seq, kind, cfg.ktup, &cfg.matrix))
        .collect();

    let mut all_fasta_res: Vec<FastaDiagScore> = vec![
        FastaDiagScore {
            initn: 0,
            init1: 0,
            opt: 0,
            best_d: 0,
        };
        n_jobs * n_targets
    ];

    if gpu.is_none() {
        let tile: usize = 64;
        if n_threads == 1 || (n_jobs * n_targets) < 256 {
            let mut ws = FastaScratch::new();
            for j_idx in 0..n_jobs {
                let q_seq = &jobs[j_idx].seq;
                let q_idx = &q_indices[j_idx];
                let dst = &mut all_fasta_res[j_idx * n_targets..(j_idx + 1) * n_targets];
                for (ti, slot) in dst.iter_mut().enumerate() {
                    *slot = fasta_score_target(
                        q_seq,
                        q_idx,
                        t_db.seq(ti),
                        &cfg.matrix,
                        cfg.gap_first,
                        cfg.gap_ext,
                        opt_cut,
                        band_half,
                        &mut ws,
                    );
                }
            }
        } else {
            let n_tiles = n_targets.div_ceil(tile);
            let total_tasks = n_jobs * n_tiles;
            let next_task = AtomicUsize::new(0);
            let workers = n_threads.min(total_tasks);
            let res_ptr = all_fasta_res.as_mut_ptr() as usize;
            let jobs_ref = &jobs;
            let qi_ref = &q_indices;
            let mat_ref = &cfg.matrix;
            let gf = cfg.gap_first;
            let ge = cfg.gap_ext;
            let next_ref = &next_task;
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(move || {
                        let mut ws = FastaScratch::new();
                        loop {
                            let task_id = next_ref.fetch_add(1, Ordering::Relaxed);
                            if task_id >= total_tasks {
                                break;
                            }
                            let j_idx = task_id / n_tiles;
                            let tid = task_id % n_tiles;
                            let start = tid * tile;
                            let end = (start + tile).min(n_targets);
                            let q_ref = jobs_ref[j_idx].seq.as_slice();
                            let q_idx = &qi_ref[j_idx];
                            // Safety: each (j_idx, start..end) range is strictly disjoint across threads.
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (res_ptr as *mut FastaDiagScore).add(j_idx * n_targets + start),
                                    end - start,
                                )
                            };
                            for (k, slot) in slice.iter_mut().enumerate() {
                                let ti = start + k;
                                *slot = fasta_score_target(
                                    q_ref,
                                    q_idx,
                                    t_db.seq(ti),
                                    mat_ref,
                                    gf,
                                    ge,
                                    opt_cut,
                                    band_half,
                                    &mut ws,
                                );
                            }
                        }
                    });
                }
            });
        }
    }

    let mut job_cursor = 0usize;

    for qi in 0..q_db.len() {
        let mut strand_jobs: Vec<usize> = Vec::new();
        while job_cursor < n_jobs && jobs[job_cursor].orig_q_idx == qi {
            strand_jobs.push(job_cursor);
            job_cursor += 1;
        }

        let mut strand_results: Vec<Vec<FastaDiagScore>> = Vec::with_capacity(strand_jobs.len());

        for &ji in &strand_jobs {
            if let Some(backend) = gpu.as_mut() {
                let q_seq = &jobs[ji].seq;
                let q_idx = &q_indices[ji];
                let mut res = vec![
                    FastaDiagScore {
                        initn: 0,
                        init1: 0,
                        opt: 0,
                        best_d: 0,
                    };
                    n_targets
                ];

                // Stage 1: multi-threaded CPU ktup seeding + top-10 diagonal rescore
                if n_threads == 1 || n_targets < 256 {
                    let mut ws = FastaScratch::new();
                    for (ti, slot) in res.iter_mut().enumerate().take(n_targets) {
                        let (initn, init1, best_d) = fasta_seed_target(
                            q_seq,
                            q_idx,
                            t_db.seq(ti),
                            &cfg.matrix,
                            cfg.gap_first,
                            cfg.gap_ext,
                            &mut ws,
                        );
                        *slot = FastaDiagScore {
                            initn,
                            init1,
                            opt: initn,
                            best_d,
                        };
                    }
                } else {
                    let tile: usize = 64;
                    let n_tiles = n_targets.div_ceil(tile);
                    let next_tile = AtomicUsize::new(0);
                    let workers = n_threads.min(n_tiles);
                    let res_ptr = res.as_mut_ptr() as usize;
                    std::thread::scope(|s| {
                        for _ in 0..workers {
                            let next_ref = &next_tile;
                            let q_ref = q_seq.as_slice();
                            let qi_ref = q_idx;
                            let mat_ref = &cfg.matrix;
                            let gf = cfg.gap_first;
                            let ge = cfg.gap_ext;
                            s.spawn(move || {
                                let mut ws = FastaScratch::new();
                                loop {
                                    let tid = next_ref.fetch_add(1, Ordering::Relaxed);
                                    if tid >= n_tiles {
                                        break;
                                    }
                                    let start = tid * tile;
                                    let end = (start + tile).min(n_targets);
                                    let slice = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (res_ptr as *mut FastaDiagScore).add(start),
                                            end - start,
                                        )
                                    };
                                    for (k, slot) in slice.iter_mut().enumerate() {
                                        let ti = start + k;
                                        let (initn, init1, best_d) = fasta_seed_target(
                                            q_ref,
                                            qi_ref,
                                            t_db.seq(ti),
                                            mat_ref,
                                            gf,
                                            ge,
                                            &mut ws,
                                        );
                                        *slot = FastaDiagScore {
                                            initn,
                                            init1,
                                            opt: initn,
                                            best_d,
                                        };
                                    }
                                }
                            });
                        }
                    });
                }

                // Stage 2: GPU batch banded SW for all targets passing opt_cut
                let mut tasks = Vec::new();
                let mut task_orig_idx = Vec::new();
                for (ti, r) in res.iter().enumerate() {
                    if r.initn >= opt_cut && r.init1 > 0 {
                        tasks.push(CudaBandedTask {
                            target_idx: orig_to_sorted[ti],
                            d_center: r.best_d,
                            band_half,
                            _pad: 0,
                        });
                        task_orig_idx.push(ti);
                    }
                }
                if !tasks.is_empty() {
                    let mut gpu_opts = vec![0i32; tasks.len()];
                    backend.score_banded(
                        q_seq,
                        &tasks,
                        cfg.gap_first,
                        cfg.gap_ext,
                        &mut gpu_opts,
                    )?;
                    for (&ti, &sc) in task_orig_idx.iter().zip(gpu_opts.iter()) {
                        res[ti].opt = sc.max(res[ti].init1);
                    }
                }
                strand_results.push(res);
            } else {
                let slice = &all_fasta_res[ji * n_targets..(ji + 1) * n_targets];
                strand_results.push(slice.to_vec());
            }
        }

        // Fit statistics on opt scores across all database targets
        let mut stats_scores = Vec::with_capacity(strand_results.len() * n_targets);
        let mut stats_lens = Vec::with_capacity(strand_results.len() * n_targets);
        for res in &strand_results {
            for r in res {
                stats_scores.push(r.opt);
            }
            stats_lens.extend_from_slice(&t_db.lens);
        }
        let stats = ScoreStatsModel::fit(
            &stats_scores,
            &stats_lens,
            q_db.lens[qi] as usize,
            &cfg.matrix,
            cfg.stats_mode,
            n_targets,
        );

        let mut hits: Vec<ScoredHit> = Vec::new();
        for (si, &ji) in strand_jobs.iter().enumerate() {
            let is_rc = jobs[ji].is_revcomp;
            for (ti, r) in strand_results[si].iter().enumerate() {
                if r.opt <= 0 {
                    continue;
                }
                let (z, bits, ev) = stats.evaluate(r.opt, t_db.lens[ti]);
                if ev <= cfg.evalue_cutoff {
                    hits.push(ScoredHit {
                        target_idx: ti,
                        is_revcomp: is_rc,
                        initn: r.initn,
                        init1: r.init1,
                        opt: r.opt,
                        best_d: r.best_d,
                        z_score: z,
                        bits,
                        evalue: ev,
                        aln: None,
                    });
                }
            }
        }

        sort_hits_deterministic(&mut hits);
        hits.truncate(cfg.max_scores);

        let need_aln = match cfg.out_fmt {
            OutputFormat::BlastTab | OutputFormat::BlastTabC | OutputFormat::SummaryTab => {
                hits.len()
            }
            OutputFormat::Classic | OutputFormat::Machine10 => hits.len().min(cfg.max_alns),
        };

        let q_fwd = q_db.seq(qi);
        let q_rc = if cfg.is_dna && strand_jobs.iter().any(|&ji| jobs[ji].is_revcomp) {
            Some(reverse_complement(q_fwd))
        } else {
            None
        };
        for h in &mut hits[..need_aln] {
            let q_seq = if h.is_revcomp {
                q_rc.as_deref().unwrap_or(q_fwd)
            } else {
                q_fwd
            };
            let t_seq = t_db.seq(h.target_idx);
            let mut aln = traceback_banded_sw(
                q_seq,
                t_seq,
                &cfg.matrix,
                cfg.gap_first,
                cfg.gap_ext,
                h.best_d,
                band_half,
            );
            // If banded score < opt (e.g. initn > banded), ensure consistent score via full traceback
            if aln.score < h.opt {
                aln = traceback_sw(q_seq, t_seq, &cfg.matrix, cfg.gap_first, cfg.gap_ext);
                h.opt = aln.score;
            }
            h.aln = Some(aln);
        }

        write_query_results(out, cfg, qi, q_db, t_db, &stats, &hits)?;
    }

    Ok(())
}

/// Strictly deterministic hit ordering: higher Z-score (lower E-value), higher opt score,
/// lower original target index, forward strand before reverse-complement.
fn sort_hits_deterministic(hits: &mut [ScoredHit]) {
    hits.sort_by(|a, b| {
        b.z_score
            .total_cmp(&a.z_score)
            .then_with(|| b.opt.cmp(&a.opt))
            .then_with(|| a.target_idx.cmp(&b.target_idx))
            .then_with(|| a.is_revcomp.cmp(&b.is_revcomp))
    });
}
