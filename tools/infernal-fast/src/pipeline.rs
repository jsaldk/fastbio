//! Complete Infernal 1.1.2 cmsearch & cmscan pipeline with lock-free multi-CM + multi-chunk
//! work-stealing parallelism (zero external crates).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::alphabet::reverse_complement;
use crate::cli::{CliConfig, CutoffMode, RunMode};
use crate::cm_dp::{
    scan_truncated_termini, score_envelope_cm, CmHit, CmScoreOpts, CmScratch, TruncMode,
};
use crate::cm_model::CmModel;
use crate::fasta::Sequence;
use crate::ffi::ComputeDevice;
use crate::hmm_filter::{
    run_hmm_filter, terminal_hmm_hint, CandidateEnvelope, FilterStats, FilterThresholds,
    HmmScratch, TerminalHint,
};
use crate::hmm_profile::HmmFilterBundle;

/// Final resolved hit ready for output / `--tblout`.
#[derive(Debug, Clone)]
pub struct ResolvedHit {
    pub model_idx: usize,
    pub seq_idx: usize,
    pub target_name: String,
    pub target_acc: String,
    pub query_name: String,
    pub query_acc: String,
    pub desc: String,
    pub is_cm: bool,
    pub mdl_from: usize,
    pub mdl_to: usize,
    /// 1-based sequence coordinates (for `-` strand: `seq_from > seq_to`, matching Infernal!).
    pub seq_from: usize,
    pub seq_to: usize,
    pub strand: char,
    pub trunc: TruncMode,
    pub pass: u8,
    pub gc: f32,
    pub bias: f32,
    pub score: f32,
    pub evalue: f64,
    /// '!' = significant (inclusion threshold), '?' = reported but below inclusion threshold.
    pub inc: char,
    /// Overlap symbol for cmscan --fmt 2 ('*' = no overlap, '^' = best in overlap, '=' = overlapped).
    pub olp: char,
}

/// Per-query execution result (for cmsearch: one per CM; for cmscan: one per query sequence).
#[derive(Debug, Clone)]
pub struct QueryResult {
    pub hits: Vec<ResolvedHit>,
    pub stats: FilterStats,
    pub residues_searched: usize,
    pub elapsed_secs: f64,
}

/// A single parallel work unit: `(model_idx, seq_idx, is_bottom_strand, chunk_start, chunk_end)`.
#[derive(Debug, Clone, Copy)]
struct WorkUnit {
    model_idx: usize,
    seq_idx: usize,
    bottom_strand: bool,
    chunk_start: usize,
    chunk_end: usize,
    is_full_seq: bool,
}

/// Execute `cmsearch` or `cmscan` over all loaded models and sequences.
pub fn run_pipeline(
    cfg: &CliConfig,
    models: &[CmModel],
    seqs: &[Sequence],
    device: ComputeDevice,
) -> Vec<QueryResult> {
    let t_global = Instant::now();
    let n_models = models.len();
    let n_seqs = seqs.len();
    let n_threads = cfg.cpu.max(1);

    // Precompute reverse-complement strands once across all models (major win for multi-CM DBs!).
    let rev_seqs: Vec<Vec<u8>> = if cfg.toponly {
        Vec::new()
    } else {
        seqs.iter().map(|s| reverse_complement(&s.seq)).collect()
    };

    // Prebuild HMM filter profiles for every CM model in parallel.
    let bundles: Vec<Option<HmmFilterBundle>> = if cfg.nohmm || cfg.max {
        vec![None; n_models]
    } else {
        let idx_ctr = AtomicUsize::new(0);
        let mut slots: Vec<Option<HmmFilterBundle>> = (0..n_models).map(|_| None).collect();
        let slot_ptrs: Vec<usize> = slots
            .iter_mut()
            .map(|s| s as *mut Option<HmmFilterBundle> as usize)
            .collect();

        std::thread::scope(|scope| {
            let workers = n_threads.min(n_models.max(1));
            for _ in 0..workers {
                let ctr = &idx_ctr;
                let ptrs = &slot_ptrs;
                scope.spawn(move || loop {
                    let mi = ctr.fetch_add(1, Ordering::Relaxed);
                    if mi >= n_models {
                        break;
                    }
                    let cm = &models[mi];
                    if let Some(ref hmm) = cm.fp7 {
                        let b = HmmFilterBundle::build(
                            hmm,
                            cm.null,
                            cm.efp7_gf,
                            cm.n2omega,
                            device,
                        );
                        unsafe {
                            *(ptrs[mi] as *mut Option<HmmFilterBundle>) = Some(b);
                        }
                    }
                });
            }
        });
        slots
    };

    // Determine global search space Z (in residues) for cmsearch; for cmscan, per-sequence Z is 2*L*n_models.
    let strands_factor = if cfg.toponly || cfg.bottomonly {
        1.0
    } else {
        2.0
    };
    let total_seq_len: usize = seqs.iter().map(|s| s.len()).sum();
    let global_z_residues = match cfg.z_mb {
        Some(mb) => mb * 1.0e6,
        None => (total_seq_len as f64) * strands_factor,
    };

    // Build chunked work units so BOTH 1-CM x 1-genome AND 288-CM x 1-genome scale across `--cpu N`!
    let raw_pairs = n_models * n_seqs * (if cfg.toponly || cfg.bottomonly { 1 } else { 2 });
    let chunk_size: usize = if n_threads == 1 || raw_pairs >= n_threads * 4 {
        2_000_000
    } else if raw_pairs <= 8 {
        // Fine chunking balances clustered operons (like 15-tRNA clusters) across all cores!
        let target_chunks = (n_threads * 6).max(1);
        let per_seq = (total_seq_len / target_chunks).max(32_000);
        per_seq.min(128_000)
    } else {
        let target_chunks = (n_threads * 3).max(1);
        let per_seq = (total_seq_len / target_chunks).max(100_000);
        per_seq.min(500_000)
    };

    let mut work: Vec<WorkUnit> = Vec::new();
    for (mi, cm) in models.iter().enumerate() {
        let cm_w = cm.w.max(64);
        let overlap = (cm_w * 2).max(256);
        for (si, seq_obj) in seqs.iter().enumerate() {
            let slen = seq_obj.len();
            if slen == 0 {
                continue;
            }
            let strands: &[bool] = match (cfg.toponly, cfg.bottomonly) {
                (true, false) => &[false],
                (false, true) => &[true],
                _ => &[false, true],
            };
            for &bottom in strands {
                if slen <= chunk_size + overlap {
                    work.push(WorkUnit {
                        model_idx: mi,
                        seq_idx: si,
                        bottom_strand: bottom,
                        chunk_start: 0,
                        chunk_end: slen,
                        is_full_seq: true,
                    });
                } else {
                    let mut pos = 0usize;
                    while pos < slen {
                        let end = (pos + chunk_size).min(slen);
                        work.push(WorkUnit {
                            model_idx: mi,
                            seq_idx: si,
                            bottom_strand: bottom,
                            chunk_start: pos,
                            chunk_end: end,
                            is_full_seq: false,
                        });
                        if end >= slen {
                            break;
                        }
                        pos = end.saturating_sub(overlap);
                    }
                }
            }
        }
    }

    // Sort work units descending by estimated cost (LPT scheduling) to eliminate multi-core tail stragglers.
    work.sort_by(|a, b| {
        let ca = models[a.model_idx].clen.max(1) * (a.chunk_end - a.chunk_start);
        let cb = models[b.model_idx].clen.max(1) * (b.chunk_end - b.chunk_start);
        cb.cmp(&ca)
    });

    let t_setup_done = t_global.elapsed().as_secs_f64();

    // Per-worker results collected without locks, merged after join.
    let next_work = AtomicUsize::new(0);
    let n_work = work.len();
    let workers = n_threads.min(n_work.max(1));

    struct WorkerOut {
        // (model_idx, seq_idx, bottom_strand, CmHit)
        hits: Vec<(usize, usize, bool, CmHit)>,
        // per-query stats indexed by (cmsearch -> model_idx, cmscan -> seq_idx)
        stats: Vec<FilterStats>,
        active_ns: u64,
    }

    let n_queries = match cfg.mode {
        RunMode::CmSearch => n_models,
        RunMode::CmScan => n_seqs,
    };

    let mut worker_outs: Vec<WorkerOut> = (0..workers)
        .map(|_| WorkerOut {
            hits: Vec::new(),
            stats: vec![FilterStats::default(); n_queries],
            active_ns: 0,
        })
        .collect();

    std::thread::scope(|scope| {
        for wout in worker_outs.iter_mut() {
            let next_ref = &next_work;
            let work_ref = &work;
            let models_ref = models;
            let bundles_ref = &bundles;
            let seqs_ref = seqs;
            let rev_ref = &rev_seqs;
            scope.spawn(move || {
                let t_worker = Instant::now();
                let mut hmm_scratch = HmmScratch::new();
                let mut cm_scratch = CmScratch::new();

                loop {
                    let wi = next_ref.fetch_add(1, Ordering::Relaxed);
                    if wi >= n_work {
                        break;
                    }
                    let u = work_ref[wi];
                    let cm = &models_ref[u.model_idx];
                    let seq_obj = &seqs_ref[u.seq_idx];
                    let full_strand: &[u8] = if u.bottom_strand {
                        &rev_ref[u.seq_idx]
                    } else {
                        &seq_obj.seq
                    };
                    let slice = &full_strand[u.chunk_start..u.chunk_end];
                    let q_idx = match cfg.mode {
                        RunMode::CmSearch => u.model_idx,
                        RunMode::CmScan => u.seq_idx,
                    };

                    // Effective Z for filter threshold selection
                    let z_res = match cfg.mode {
                        RunMode::CmSearch => global_z_residues,
                        RunMode::CmScan => match cfg.z_mb {
                            Some(mb) => mb * 1.0e6,
                            None => (seq_obj.len() as f64) * strands_factor * (n_models as f64),
                        },
                    };
                    let fz_mb = cfg.fz_mb.unwrap_or(z_res / 1.0e6);
                    let thresholds = FilterThresholds::for_search_space(
                        fz_mb,
                        cfg.rfam,
                        cfg.mid,
                        cfg.nohmm || cfg.max,
                        cfg.fmid,
                    );

                    // Compute CYK filter score threshold (F6) and reporting score floor
                    let cyk_stats = cm.mode_stats(cfg.glocal, true);
                    let final_stats = cm.mode_stats(cfg.glocal, cfg.cyk);
                    let cyk_thresh = if thresholds.f6_cyk >= 1.0 {
                        -100.0
                    } else if let Some(cs) = cyk_stats {
                        cs.score_for_pvalue(thresholds.f6_cyk) - 1.5
                    } else {
                        0.0
                    };
                    let report_floor = reporting_score_floor(cfg, cm, final_stats, z_res);

                    // 1. Produce candidate envelopes (via HMM filter or full-slice QDB when --nohmm/--max)
                    let mut envelopes: Vec<CandidateEnvelope> = Vec::new();
                    let use_qdb_only = thresholds.skip_all_hmm || bundles_ref[u.model_idx].is_none();

                    if use_qdb_only {
                        let win_sz = (cm.w * 4).max(512);
                        let step = (cm.w * 2).max(256);
                        let mut p = 0usize;
                        while p < slice.len() {
                            let e = (p + win_sz).min(slice.len()) - 1;
                            envelopes.push(CandidateEnvelope {
                                start: p,
                                end: e,
                                hmm_score: 0.0,
                                hmm_bias: 0.0,
                                col_min: Vec::new(),
                                col_max: Vec::new(),
                            });
                            if e + 1 >= slice.len() {
                                break;
                            }
                            p += step;
                        }
                    } else if let Some(ref bundle) = bundles_ref[u.model_idx] {
                        envelopes = run_hmm_filter(
                            bundle,
                            cm.w,
                            slice,
                            &thresholds,
                            device,
                            &mut hmm_scratch,
                            &mut wout.stats[q_idx],
                        );
                    }

                    let cm_opts = CmScoreOpts {
                        glocal: cfg.glocal,
                        cyk_only: cfg.cyk,
                        use_qdb_only,
                        nonull3: cfg.nonull3,
                        cyk_thresh,
                        min_report_score: report_floor,
                        device,
                    };

                    // 2. Score envelopes with CM CYK + Inside (or report HMM directly if --hmmonly)
                    if cfg.hmmonly {
                        for env in &envelopes {
                            let sc = env.hmm_score - env.hmm_bias;
                            if sc >= report_floor {
                                let subseq = &slice[env.start..=env.end];
                                wout.hits.push((
                                    u.model_idx,
                                    u.seq_idx,
                                    u.bottom_strand,
                                    CmHit {
                                        seq_start: u.chunk_start + env.start,
                                        seq_end: u.chunk_start + env.end,
                                        mdl_from: 1,
                                        mdl_to: cm.clen,
                                        score: sc,
                                        bias: env.hmm_bias,
                                        gc: crate::alphabet::gc_fraction(subseq),
                                        trunc: TruncMode::None,
                                        pass: 1,
                                        is_cm: false,
                                    },
                                ));
                            }
                        }
                    } else {
                        let t_cm = Instant::now();
                        for env in &envelopes {
                            let (env_hits, passed_cyk) =
                                score_envelope_cm(cm, slice, env, &cm_opts, &mut cm_scratch);
                            if passed_cyk {
                                wout.stats[q_idx].cyk_passed += 1;
                            }
                            for mut hit in env_hits {
                                if hit.score >= report_floor {
                                    hit.seq_start += u.chunk_start;
                                    hit.seq_end += u.chunk_start;
                                    wout.hits.push((u.model_idx, u.seq_idx, u.bottom_strand, hit));
                                }
                            }
                        }
                        wout.stats[q_idx].ns_cm += t_cm.elapsed().as_nanos() as u64;
                    }

                    // 3. Pass-2 truncated hit search at sequence termini (HMM-gated & HMM-banded, once per full strand)
                    if !cfg.notrunc && !cfg.hmmonly && (u.is_full_seq || u.chunk_start == 0) {
                        let t_tr = Instant::now();
                        let w_term = cm.w.min(full_strand.len());
                        let (hint_5p, hint_3p) = if let Some(ref bundle) = bundles_ref[u.model_idx] {
                            let p5 = terminal_hmm_hint(
                                bundle,
                                &full_strand[..w_term],
                                true,
                                &thresholds,
                                device,
                                &mut hmm_scratch,
                            );
                            let p3 = terminal_hmm_hint(
                                bundle,
                                &full_strand[full_strand.len() - w_term..],
                                false,
                                &thresholds,
                                device,
                                &mut hmm_scratch,
                            );
                            (p5, p3)
                        } else {
                            let mk = || TerminalHint {
                                eff_len: w_term,
                                col_min: Vec::new(),
                                col_max: Vec::new(),
                            };
                            (Some(mk()), Some(mk()))
                        };
                        if hint_5p.is_some() || hint_3p.is_some() {
                            let trunc_hits = scan_truncated_termini(
                                cm,
                                full_strand,
                                &cm_opts,
                                hint_5p.as_ref(),
                                hint_3p.as_ref(),
                                &mut cm_scratch,
                            );
                            for th in trunc_hits {
                                wout.hits.push((u.model_idx, u.seq_idx, u.bottom_strand, th));
                            }
                        }
                        wout.stats[q_idx].ns_trunc += t_tr.elapsed().as_nanos() as u64;
                    }
                }
                wout.active_ns = t_worker.elapsed().as_nanos() as u64;
            });
        }
    });

    // Aggregate per-query stats & raw hits, resolve overlaps, compute E-values, and sort!
    let mut query_stats = vec![FilterStats::default(); n_queries];
    let mut grouped_hits: Vec<Vec<(usize, usize, bool, CmHit)>> = vec![Vec::new(); n_queries];

    let mut worker_min_ms = f64::INFINITY;
    let mut worker_max_ms = 0.0f64;
    for wout in worker_outs {
        let wms = (wout.active_ns as f64) * 1.0e-6;
        if wms < worker_min_ms {
            worker_min_ms = wms;
        }
        if wms > worker_max_ms {
            worker_max_ms = wms;
        }
        for (qs, ws) in query_stats.iter_mut().zip(wout.stats.iter()) {
            qs.add_assign(ws);
        }
        for item in wout.hits {
            let q = match cfg.mode {
                RunMode::CmSearch => item.0,
                RunMode::CmScan => item.1,
            };
            grouped_hits[q].push(item);
        }
    }

    let elapsed_total = t_global.elapsed().as_secs_f64();
    if std::env::var_os("IFAST_PROFILE").is_some() {
        let mut tot = FilterStats::default();
        for s in &query_stats {
            tot.add_assign(s);
        }
        let ms = |ns: u64| (ns as f64) * 1.0e-6;
        let cpu_sum = ms(
            tot.ns_ssv
                + tot.ns_vit
                + tot.ns_lfwd
                + tot.ns_gfwd
                + tot.ns_back
                + tot.ns_cm
                + tot.ns_trunc,
        )
        .max(1.0);
        eprintln!(
            "[IFAST_PROFILE] wall={:.3}s setup={:.3}s workers={} worker_ms=[{:.0}..{:.0}]",
            elapsed_total, t_setup_done, workers, worker_min_ms, worker_max_ms
        );
        eprintln!(
            "[IFAST_PROFILE] cpu_ms: ssv={:.0} ({:.1}%) vit={:.0} ({:.1}%) lfwd={:.0} ({:.1}%) gfwd={:.0} ({:.1}%) back={:.0} ({:.1}%) cm={:.0} ({:.1}%) trunc={:.0} ({:.1}%)",
            ms(tot.ns_ssv), 100.0 * ms(tot.ns_ssv) / cpu_sum,
            ms(tot.ns_vit), 100.0 * ms(tot.ns_vit) / cpu_sum,
            ms(tot.ns_lfwd), 100.0 * ms(tot.ns_lfwd) / cpu_sum,
            ms(tot.ns_gfwd), 100.0 * ms(tot.ns_gfwd) / cpu_sum,
            ms(tot.ns_back), 100.0 * ms(tot.ns_back) / cpu_sum,
            ms(tot.ns_cm), 100.0 * ms(tot.ns_cm) / cpu_sum,
            ms(tot.ns_trunc), 100.0 * ms(tot.ns_trunc) / cpu_sum,
        );
        eprintln!(
            "[IFAST_PROFILE] counts: ssv_win={} lfwd_pass={} lfwd_bias={} gfwd_pass={} gfwd_bias={} env={} cyk_pass={} | ssv_Mbp={:.1} lfwd_Mbp={:.1} gfwd_Mbp={:.1}",
            tot.ssv_windows, tot.lfwd_windows, tot.lfwd_bias_windows,
            tot.gfwd_windows, tot.gfwd_bias_windows, tot.envelopes, tot.cyk_passed,
            (tot.ssv_residues as f64) * 1.0e-6,
            (tot.lfwd_residues as f64) * 1.0e-6,
            (tot.gfwd_residues as f64) * 1.0e-6,
        );
    }
    let per_q_elapsed = elapsed_total / (n_queries.max(1) as f64);

    let mut results = Vec::with_capacity(n_queries);
    for q in 0..n_queries {
        let mut raw = std::mem::take(&mut grouped_hits[q]);
        // Sort descending by score before per-(model, seq, strand) overlap removal (deterministic tie-break)
        raw.sort_by(|a, b| {
            b.3.score
                .partial_cmp(&a.3.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.seq_start.cmp(&b.3.seq_start))
                .then_with(|| a.3.seq_end.cmp(&b.3.seq_end))
        });

        // Deduplicate overlapping hits for the SAME (model_idx, seq_idx, bottom_strand)
        let mut kept: Vec<(usize, usize, bool, CmHit)> = Vec::new();
        for cand in raw {
            let overlaps = kept.iter().any(|k| {
                k.0 == cand.0
                    && k.1 == cand.1
                    && k.2 == cand.2
                    && k.3.seq_start <= cand.3.seq_end
                    && cand.3.seq_start <= k.3.seq_end
            });
            if !overlaps {
                kept.push(cand);
            }
        }

        // Convert to ResolvedHit with exact E-value, reporting/inclusion filter, and strand coordinates
        let mut resolved: Vec<ResolvedHit> = Vec::new();
        for (mi, si, bottom, hit) in kept {
            let cm = &models[mi];
            let seq = &seqs[si];
            let z_res = match cfg.mode {
                RunMode::CmSearch => global_z_residues,
                RunMode::CmScan => match cfg.z_mb {
                    Some(mb) => mb * 1.0e6,
                    None => (seq.len() as f64) * strands_factor * (n_models as f64),
                },
            };

            let eval = if let Some(st) = cm.mode_stats(cfg.glocal, cfg.cyk) {
                st.evalue(hit.score as f64, z_res)
            } else {
                f64::INFINITY
            };

            if !passes_reporting_threshold(cfg, cm, hit.score, eval) {
                continue;
            }
            let inc = if passes_inclusion_threshold(cfg, cm, hit.score, eval) {
                '!'
            } else {
                '?'
            };

            // Convert strand 0-based [seq_start, seq_end] to 1-based genomic coordinates
            // For bottom strand: Infernal reports seq_from > seq_to (1-based coordinates on top strand!)
            let (seq_from, seq_to, strand_ch) = if bottom {
                let slen = seq.len();
                (slen - hit.seq_start, slen - hit.seq_end, '-')
            } else {
                (hit.seq_start + 1, hit.seq_end + 1, '+')
            };

            let cm_acc = cm.acc.clone().unwrap_or_else(|| "-".to_string());
            let cm_desc = cm.desc.clone().unwrap_or_else(|| "-".to_string());
            let seq_desc = if seq.desc.is_empty() {
                "-".to_string()
            } else {
                seq.desc.clone()
            };

            let (target_name, target_acc, query_name, query_acc, desc) = match cfg.mode {
                RunMode::CmSearch => (
                    seq.name.clone(),
                    "-".to_string(),
                    cm.name.clone(),
                    cm_acc,
                    seq_desc,
                ),
                RunMode::CmScan => (
                    cm.name.clone(),
                    cm_acc,
                    seq.name.clone(),
                    "-".to_string(),
                    cm_desc,
                ),
            };

            if hit.trunc != TruncMode::None {
                query_stats[q].trunc_hits += 1;
            }
            resolved.push(ResolvedHit {
                model_idx: mi,
                seq_idx: si,
                target_name,
                target_acc,
                query_name,
                query_acc,
                desc,
                is_cm: hit.is_cm,
                mdl_from: hit.mdl_from,
                mdl_to: hit.mdl_to,
                seq_from,
                seq_to,
                strand: strand_ch,
                trunc: hit.trunc,
                pass: hit.pass,
                gc: hit.gc,
                bias: hit.bias,
                score: hit.score,
                evalue: eval,
                inc,
                olp: '*',
            });
        }

        // Sort final hits: E-value ascending, score descending, then deterministic coordinates
        resolved.sort_by(|a, b| {
            a.evalue
                .partial_cmp(&b.evalue)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.model_idx.cmp(&b.model_idx))
                .then_with(|| a.seq_idx.cmp(&b.seq_idx))
                .then_with(|| a.strand.cmp(&b.strand))
                .then_with(|| a.seq_from.cmp(&b.seq_from))
                .then_with(|| a.seq_to.cmp(&b.seq_to))
        });

        // For cmscan, mark cross-model overlaps ('^' for best-scoring in overlap, '=' for lower-scoring)
        if cfg.mode == RunMode::CmScan {
            annotate_cmscan_overlaps(&mut resolved);
        }

        query_stats[q].hits_reported = resolved.len();
        let residues_searched = match cfg.mode {
            RunMode::CmSearch => (total_seq_len as f64 * strands_factor) as usize,
            RunMode::CmScan => (seqs[q].len() as f64 * strands_factor) as usize,
        };

        results.push(QueryResult {
            hits: resolved,
            stats: query_stats[q].clone(),
            residues_searched,
            elapsed_secs: per_q_elapsed,
        });
    }

    results
}

fn reporting_score_floor(
    cfg: &CliConfig,
    cm: &CmModel,
    stats: Option<crate::cm_model::ExpTailStats>,
    z_res: f64,
) -> f32 {
    match cfg.cutoff {
        CutoffMode::Ga => cm.ga.unwrap_or(0.0),
        CutoffMode::Tc => cm.tc.unwrap_or(0.0),
        CutoffMode::Nc => cm.nc.unwrap_or(0.0),
        CutoffMode::BitScore(t) => t,
        CutoffMode::EValue(e) => {
            if let Some(st) = stats {
                st.score_for_evalue(e, z_res) - 0.5
            } else {
                0.0
            }
        }
    }
}

fn passes_reporting_threshold(cfg: &CliConfig, cm: &CmModel, score: f32, evalue: f64) -> bool {
    match cfg.cutoff {
        CutoffMode::Ga => score >= cm.ga.unwrap_or(0.0),
        CutoffMode::Tc => score >= cm.tc.unwrap_or(0.0),
        CutoffMode::Nc => score >= cm.nc.unwrap_or(0.0),
        CutoffMode::BitScore(t) => score >= t,
        CutoffMode::EValue(e) => evalue <= e,
    }
}

fn passes_inclusion_threshold(cfg: &CliConfig, cm: &CmModel, score: f32, evalue: f64) -> bool {
    match cfg.cutoff {
        CutoffMode::Ga => return score >= cm.ga.unwrap_or(0.0),
        CutoffMode::Tc => return score >= cm.tc.unwrap_or(0.0),
        CutoffMode::Nc => return score >= cm.nc.unwrap_or(0.0),
        _ => {}
    }
    if let Some(inc_t) = cfg.inc_t {
        score >= inc_t
    } else {
        evalue <= cfg.inc_e
    }
}

fn annotate_cmscan_overlaps(hits: &mut [ResolvedHit]) {
    let n = hits.len();
    let mut is_lower = vec![false; n];
    let mut has_overlap = vec![false; n];

    for i in 0..n {
        let (ai, bi) = if hits[i].seq_from <= hits[i].seq_to {
            (hits[i].seq_from, hits[i].seq_to)
        } else {
            (hits[i].seq_to, hits[i].seq_from)
        };
        for j in (i + 1)..n {
            if hits[i].strand != hits[j].strand {
                continue;
            }
            let (aj, bj) = if hits[j].seq_from <= hits[j].seq_to {
                (hits[j].seq_from, hits[j].seq_to)
            } else {
                (hits[j].seq_to, hits[j].seq_from)
            };
            if ai <= bj && aj <= bi {
                has_overlap[i] = true;
                has_overlap[j] = true;
                // hits are already sorted best-first
                is_lower[j] = true;
            }
        }
    }

    for i in 0..n {
        hits[i].olp = if !has_overlap[i] {
            '*'
        } else if is_lower[i] {
            '='
        } else {
            '^'
        };
    }
}
