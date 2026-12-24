//! Multi-threaded CPU SIMD and dual-CUDA 13/12 search engine for `tblastx-fast`.
//! Guarantees 100% byte-exact determinism across CPU 1t, Nt, scalar, AVX2, AVX-512, and GPU CU13/CU12.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::alphabet::AA_SENTINEL;
use crate::blastdb::NuclBlastDb;
use crate::cli::{CliArgs, DeviceMode};
use crate::cuda::{CudaBackend, CudaSubjTileMeta};
use crate::fasta::{read_nucl_fasta, FastaRecord};
use crate::gencode::{aa_to_nt_coords, genetic_code, GeneticCode};
use crate::lookup::QueryIndex;
use crate::matrix::{load_matrix, ScoreMatrix};
use crate::output::{DbSummary, QueryResult, SubjectHit};
use crate::seg::seg_mask;
use crate::simd::{self, RawHsp, CPU_DIAG_SIZE};
use crate::sumstats::{compute_evalues_and_filter, deduplicate_hsps, ScoredHsp};

const ALL_SUBJ_FRAMES: [i8; 6] = [1, 2, 3, -1, -2, -3];

enum SubjectSource {
    Fasta {
        path: String,
        records: Vec<FastaRecord>,
        total_nt: i64,
    },
    BlastDb(NuclBlastDb),
}

impl SubjectSource {
    fn num_seqs(&self) -> usize {
        match self {
            SubjectSource::Fasta { records, .. } => records.len(),
            SubjectSource::BlastDb(db) => db.num_seqs,
        }
    }

    fn summary(&self) -> DbSummary {
        match self {
            SubjectSource::Fasta { path, records, total_nt } => DbSummary {
                name: path.clone(),
                is_subject_file: true,
                num_seqs: records.len(),
                total_nt: *total_nt,
            },
            SubjectSource::BlastDb(db) => DbSummary {
                name: db.name.clone(),
                is_subject_file: false,
                num_seqs: db.num_seqs,
                total_nt: db.total_length,
            },
        }
    }

    fn decode_nt(&self, s_idx: usize, buf: &mut Vec<u8>) {
        match self {
            SubjectSource::Fasta { records, .. } => {
                buf.clear();
                buf.extend_from_slice(&records[s_idx].seq);
            }
            SubjectSource::BlastDb(db) => {
                db.decode_nucleotide(s_idx as u32, buf);
            }
        }
    }

    fn header_and_len(&self, s_idx: usize) -> (String, String, usize) {
        match self {
            SubjectSource::Fasta { records, .. } => {
                let r = &records[s_idx];
                (r.id.clone(), r.title.clone(), r.seq.len())
            }
            SubjectSource::BlastDb(db) => {
                let (id, title) = db.header_id_and_title(s_idx as u32);
                let len = db.nucl_len(s_idx as u32);
                (id, title, len)
            }
        }
    }
}

struct QueryStats {
    l_eff: i64,
    m_eff: i64,
    n_eff: i64,
    search_space: f64,
    min_raw: i32,
}

fn materialize_hsp(
    raw: &RawHsp,
    q_idx: &QueryIndex,
    s_frame: i8,
    s_aa: &[u8],
    mat: &ScoreMatrix,
) -> Option<(u32, ScoredHsp)> {
    let qf = q_idx.find_frame(raw.q_start)?;
    if raw.q_end > qf.concat_start + qf.len {
        return None;
    }
    let qa0 = (raw.q_start - qf.concat_start) as usize;
    let qa1 = (raw.q_end - qf.concat_start) as usize;
    let sa0 = raw.s_start as usize;
    let sa1 = raw.s_end as usize;
    if qa1 <= qa0 || sa1 <= sa0 || (qa1 - qa0) != (sa1 - sa0) || sa1 > s_aa.len() {
        return None;
    }

    let q_slice = &qf.unmasked_aa[qa0..qa1];
    let s_slice = &s_aa[sa0..sa1];
    let mut nident = 0u32;
    let mut positive = 0u32;
    let mut mismatch = 0u32;
    for (&qa, &sa) in q_slice.iter().zip(s_slice.iter()) {
        if qa == sa {
            nident += 1;
            positive += 1;
        } else {
            mismatch += 1;
            if mat.score(qa, sa) > 0 {
                positive += 1;
            }
        }
    }

    Some((
        qf.q_idx,
        ScoredHsp {
            q_frame: qf.frame,
            s_frame,
            q_aa_start: qa0 as u32,
            q_aa_end: qa1 as u32,
            s_aa_start: sa0 as u32,
            s_aa_end: sa1 as u32,
            raw_score: raw.score,
            bitscore: 0.0,
            evalue: 0.0,
            num_linked: 1,
            nident,
            positive,
            mismatch,
            qseq: q_slice.to_vec(),
            sseq: s_slice.to_vec(),
        },
    ))
}

fn finalize_pair_hsps(
    q_idx: usize,
    q_nt_len: usize,
    s_idx: u32,
    s_nt_len: usize,
    mut hsps: Vec<ScoredHsp>,
    qstats: &QueryStats,
    cfg: &CliArgs,
    mat: &ScoreMatrix,
    src: &SubjectSource,
) -> Option<SubjectHit> {
    if hsps.is_empty() {
        return None;
    }
    deduplicate_hsps(&mut hsps);
    compute_evalues_and_filter(
        &mut hsps,
        mat,
        qstats.l_eff,
        qstats.m_eff,
        qstats.n_eff,
        qstats.search_space,
        s_nt_len,
        cfg.evalue,
        cfg.sum_stats,
        cfg.max_intron_length,
    );
    if cfg.qcov_hsp_perc > 0.0 && q_nt_len > 0 {
        hsps.retain(|h| {
            let (qs, qe) = aa_to_nt_coords(q_nt_len, h.q_frame, h.q_aa_start as usize, h.q_aa_end as usize);
            let cov = ((qe.abs_diff(qs) + 1) as f64) * 100.0 / (q_nt_len as f64);
            cov >= cfg.qcov_hsp_perc
        });
    }
    if hsps.is_empty() {
        return None;
    }

    // Deterministic NCBI BLAST+ HSP ordering within a subject
    hsps.sort_unstable_by(|a, b| {
        a.evalue
            .total_cmp(&b.evalue)
            .then_with(|| b.raw_score.cmp(&a.raw_score))
            .then_with(|| {
                let (qa, _) = aa_to_nt_coords(q_nt_len, a.q_frame, a.q_aa_start as usize, a.q_aa_end as usize);
                let (qb, _) = aa_to_nt_coords(q_nt_len, b.q_frame, b.q_aa_start as usize, b.q_aa_end as usize);
                qa.cmp(&qb)
            })
            .then_with(|| {
                let (sa, _) = aa_to_nt_coords(s_nt_len, a.s_frame, a.s_aa_start as usize, a.s_aa_end as usize);
                let (sb, _) = aa_to_nt_coords(s_nt_len, b.s_frame, b.s_aa_start as usize, b.s_aa_end as usize);
                sa.cmp(&sb)
            })
            .then_with(|| b.q_frame.cmp(&a.q_frame))
            .then_with(|| b.s_frame.cmp(&a.s_frame))
    });
    if let Some(mh) = cfg.max_hsps {
        hsps.truncate(mh);
    }

    let best_evalue = hsps[0].evalue;
    let best_score = hsps.iter().map(|h| h.raw_score).max().unwrap_or(0);
    let best_bitscore = hsps[0].bitscore;
    let (s_id, s_title, _) = src.header_and_len(s_idx as usize);
    let _ = q_idx;

    Some(SubjectHit {
        s_idx,
        s_id,
        s_title,
        s_nt_len,
        best_evalue,
        best_score,
        best_bitscore,
        hsps,
    })
}

pub fn run_search(
    cfg: &CliArgs,
) -> Result<(Vec<QueryResult>, ScoreMatrix, DbSummary, i32, i32), String> {
    let verbose = std::env::var("TBLASTX_FAST_VERBOSE").map(|v| v == "1").unwrap_or(false);
    let t0 = Instant::now();

    simd::set_override(cfg.simd_override);

    let mat = load_matrix(&cfg.matrix)?;
    let q_gcode = genetic_code(cfg.query_gencode)?;
    let db_gcode = genetic_code(cfg.db_gencode)?;

    let threshold = cfg.threshold.unwrap_or(mat.default_threshold);
    let window_size = cfg.window_size.unwrap_or(mat.default_window_size);
    let xdrop_raw = mat.xdrop_bits_to_raw(cfg.xdrop_ungap);

    // Select backend: default --device cpu opens ZERO CUDA libraries!
    let cuda_backend: Option<CudaBackend> = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            let b = CudaBackend::try_load(cfg.gpu_id)
                .map_err(|e| format!("GPU requested (--device gpu / --gpu) but unavailable: {e}"))?;
            Some(b)
        }
        DeviceMode::Auto => CudaBackend::try_load(cfg.gpu_id).ok(),
    };

    // Load queries
    let queries = read_nucl_fasta(&cfg.query)?;

    // Open subject source (-subject or -db)
    let src = if let Some(ref db_name) = cfg.db {
        SubjectSource::BlastDb(NuclBlastDb::open(db_name)?)
    } else if let Some(ref subj_path) = cfg.subject {
        let records = read_nucl_fasta(subj_path)?;
        let total_nt: i64 = records.iter().map(|r| r.seq.len() as i64).sum();
        SubjectSource::Fasta {
            path: subj_path.clone(),
            records,
            total_nt,
        }
    } else {
        return Err("Either -db or -subject must be specified.".into());
    };

    let db_summary = src.summary();
    let eff_db_nt = cfg.dbsize.unwrap_or(db_summary.total_nt);
    let db_aa_len = eff_db_nt / 3;
    let db_num_seqs = db_summary.num_seqs as i64;

    // Precompute per-query Karlin-Altschul search space & preliminary cutoff
    let mut q_stats = Vec::with_capacity(queries.len());
    let mut global_min_raw = i32::MAX;
    for q in &queries {
        let q_aa = (q.seq.len() / 3) as i64;
        let (l_eff, m_eff, n_eff, mut sp) = mat.effective_search_space(q_aa, db_aa_len, db_num_seqs);
        if let Some(custom_sp) = cfg.searchsp {
            if custom_sp > 0 {
                sp = custom_sp as f64;
            }
        }
        let min_raw = mat.prelim_raw_cutoff(sp, cfg.evalue, cfg.sum_stats);
        global_min_raw = global_min_raw.min(min_raw);
        q_stats.push(QueryStats {
            l_eff,
            m_eff,
            n_eff,
            search_space: sp,
            min_raw,
        });
    }
    if global_min_raw == i32::MAX {
        global_min_raw = 20;
    }

    // Translate all query frames + apply SEG masking
    let active_q_frames = cfg.strand.frames();
    let mut frame_inputs = Vec::with_capacity(queries.len() * active_q_frames.len());
    let mut rc_scratch = Vec::new();
    for (qi, q) in queries.iter().enumerate() {
        for &frame in active_q_frames {
            let mut unmasked = Vec::new();
            simd::translate_frame(&q.seq, frame, &q_gcode.table, &mut rc_scratch, &mut unmasked);
            if unmasked.len() < cfg.word_size as usize {
                continue;
            }
            let (ext_aa, seed_aa) = if let Some(seg_p) = cfg.seg {
                let masked = seg_mask(&unmasked, seg_p);
                if cfg.soft_masking {
                    (unmasked.clone(), masked)
                } else {
                    (masked.clone(), masked)
                }
            } else {
                (unmasked.clone(), unmasked.clone())
            };
            frame_inputs.push((qi as u32, frame, unmasked, ext_aa, seed_aa));
        }
    }

    let q_index = QueryIndex::build(
        frame_inputs,
        &mat,
        cfg.word_size,
        threshold,
        cuda_backend.is_some(),
    )?;
    let t_idx = Instant::now();

    // Collect hits per query
    let mut per_query_hits: Vec<Vec<SubjectHit>> = vec![Vec::new(); queries.len()];

    if let Some(ref cuda) = cuda_backend {
        if !q_index.blocks.is_empty() && src.num_seqs() > 0 {
            run_gpu_scan(
                cuda,
                &q_index,
                &queries,
                &q_stats,
                &src,
                &db_gcode,
                cfg,
                &mat,
                window_size,
                xdrop_raw,
                global_min_raw,
                &mut per_query_hits,
            )?;
        }
    } else if !q_index.blocks.is_empty() && src.num_seqs() > 0 {
        run_cpu_scan(
            &q_index,
            &queries,
            &q_stats,
            &src,
            &db_gcode,
            cfg,
            &mat,
            window_size,
            xdrop_raw,
            global_min_raw,
            &mut per_query_hits,
        );
    }

    let t_scan = Instant::now();

    // Deterministic final sorting and truncation per query
    let max_targets = cfg.max_target_seqs.unwrap_or(500);
    let mut results = Vec::with_capacity(queries.len());
    for (qi, q) in queries.iter().enumerate() {
        let mut hits = std::mem::take(&mut per_query_hits[qi]);
        hits.sort_unstable_by(|a, b| {
            a.best_evalue
                .total_cmp(&b.best_evalue)
                .then_with(|| b.best_score.cmp(&a.best_score))
                .then_with(|| a.s_idx.cmp(&b.s_idx))
        });
        hits.truncate(max_targets);
        results.push(QueryResult {
            q_id: q.id.clone(),
            q_title: q.title.clone(),
            q_nt_len: q.seq.len(),
            search_space: q_stats[qi].search_space,
            hits,
        });
    }

    if verbose {
        let backend_label = match &cuda_backend {
            Some(c) => format!("GPU({})", c.device_name),
            None => format!("CPU({}, {}t)", simd::level_name(simd::active_level()), cfg.num_threads),
        };
        eprintln!(
            "[tblastx-fast] backend={} blocks={} entries={} index={:.3}s scan={:.3}s total={:.3}s",
            backend_label,
            q_index.blocks.len(),
            q_index.all_entries.len(),
            (t_idx - t0).as_secs_f64(),
            (t_scan - t_idx).as_secs_f64(),
            t0.elapsed().as_secs_f64()
        );
    }

    Ok((results, mat, db_summary, threshold, window_size))
}

#[allow(clippy::too_many_arguments)]
fn run_cpu_scan(
    q_index: &QueryIndex,
    queries: &[FastaRecord],
    q_stats: &[QueryStats],
    src: &SubjectSource,
    db_gcode: &GeneticCode,
    cfg: &CliArgs,
    mat: &ScoreMatrix,
    window_size: i32,
    xdrop_raw: i32,
    global_min_raw: i32,
    per_query_hits: &mut [Vec<SubjectHit>],
) {
    let num_subjs = src.num_seqs();
    let tsize_plus_1 = q_index.table_size as usize + 1;
    let bs_words = q_index.bitset_words as usize;

    // When there are few large subjects (e.g. 12 chromosomes in a genome), parallelize across
    // (subject, s_frame) pairs (num_subjs * 6 tasks) so all CPU threads stay busy!
    if num_subjs < cfg.num_threads * 4 && cfg.num_threads > 1 {
        let total_tasks = num_subjs * ALL_SUBJ_FRAMES.len();
        let n_threads = cfg.num_threads.min(total_tasks.max(1));
        let next_task = AtomicUsize::new(0);

        let thread_raw: Vec<Vec<(usize, u32, usize, ScoredHsp)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                handles.push(scope.spawn(|| {
                    let mut local_hsps: Vec<(usize, u32, usize, ScoredHsp)> = Vec::new();
                    let mut nt_buf: Vec<u8> = Vec::new();
                    let mut last_s_idx: usize = usize::MAX;
                    let mut rc_scratch: Vec<u8> = Vec::new();
                    let mut s_aa: Vec<u8> = Vec::new();
                    let mut s_words: Vec<u16> = Vec::new();
                    let mut diag_buf = vec![0u32; CPU_DIAG_SIZE];
                    let mut diag_base: u32 = 0;
                    let mut scratch_hsps: Vec<RawHsp> = Vec::new();
                    let mut raw_hsps: Vec<RawHsp> = Vec::new();

                    loop {
                        let t = next_task.fetch_add(1, Ordering::Relaxed);
                        if t >= total_tasks {
                            break;
                        }
                        let s_idx = t / ALL_SUBJ_FRAMES.len();
                        let s_frame = ALL_SUBJ_FRAMES[t % ALL_SUBJ_FRAMES.len()];
                        if s_idx != last_s_idx {
                            src.decode_nt(s_idx, &mut nt_buf);
                            last_s_idx = s_idx;
                        }
                        let s_nt_len = nt_buf.len();
                        if s_nt_len < 3 * (cfg.word_size as usize) {
                            continue;
                        }
                        simd::translate_frame(
                            &nt_buf,
                            s_frame,
                            &db_gcode.table,
                            &mut rc_scratch,
                            &mut s_aa,
                        );
                        if s_aa.len() < cfg.word_size as usize {
                            continue;
                        }
                        let nw = simd::encode_words(&s_aa, cfg.word_size, &mut s_words);
                        if nw == 0 {
                            continue;
                        }

                        raw_hsps.clear();
                        for blk in &q_index.blocks {
                            let off_s = blk.off_base as usize;
                            let ent_s = blk.ent_base as usize;
                            let bs_s = blk.bitset_base as usize;
                            let offsets = &q_index.all_offsets[off_s..off_s + tsize_plus_1];
                            let ent_len = offsets[q_index.table_size as usize] as usize;
                            let entries = &q_index.all_entries[ent_s..ent_s + ent_len];
                            let bitset = &q_index.all_bitsets[bs_s..bs_s + bs_words];

                            simd::scan_superblock(
                                &q_index.q_concat,
                                blk.q_base,
                                offsets,
                                entries,
                                bitset,
                                &s_aa,
                                &s_words[..nw],
                                0,
                                cfg.word_size,
                                window_size,
                                xdrop_raw,
                                global_min_raw,
                                &mat.scores,
                                &mut diag_buf,
                                &mut diag_base,
                                &mut scratch_hsps,
                                &mut raw_hsps,
                            );
                        }

                        for raw in &raw_hsps {
                            if let Some((qi, hsp)) =
                                materialize_hsp(raw, q_index, s_frame, &s_aa, mat)
                            {
                                let qui = qi as usize;
                                if hsp.raw_score >= q_stats[qui].min_raw {
                                    local_hsps.push((qui, s_idx as u32, s_nt_len, hsp));
                                }
                            }
                        }
                    }
                    local_hsps
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("worker thread panicked"))
                .collect()
        });

        let mut grouped: HashMap<(usize, u32), (usize, Vec<ScoredHsp>)> = HashMap::new();
        for vec in thread_raw {
            for (qi, s_idx, s_nt_len, hsp) in vec {
                let e = grouped.entry((qi, s_idx)).or_insert_with(|| (s_nt_len, Vec::new()));
                e.1.push(hsp);
            }
        }
        for ((qi, s_idx), (s_nt_len, hsps)) in grouped {
            if let Some(hit) = finalize_pair_hsps(
                qi,
                queries[qi].seq.len(),
                s_idx,
                s_nt_len,
                hsps,
                &q_stats[qi],
                cfg,
                mat,
                src,
            ) {
                per_query_hits[qi].push(hit);
            }
        }
        return;
    }

    let n_threads = cfg.num_threads.min(num_subjs.max(1));
    let next_s = AtomicUsize::new(0);
    let chunk_size: usize = if num_subjs > 256 { 8 } else { 1 };

    let thread_results: Vec<Vec<(usize, SubjectHit)>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            handles.push(scope.spawn(|| {
                let mut local_hits: Vec<(usize, SubjectHit)> = Vec::new();
                let mut nt_buf: Vec<u8> = Vec::new();
                let mut rc_scratch: Vec<u8> = Vec::new();
                let mut s_aa: Vec<u8> = Vec::new();
                let mut s_words: Vec<u16> = Vec::new();
                let mut diag_buf = vec![0u32; CPU_DIAG_SIZE];
                let mut diag_base: u32 = 0;
                let mut scratch_hsps: Vec<RawHsp> = Vec::new();
                let mut raw_hsps: Vec<RawHsp> = Vec::new();
                let mut pair_map: HashMap<usize, Vec<ScoredHsp>> = HashMap::new();

                loop {
                    let start = next_s.fetch_add(chunk_size, Ordering::Relaxed);
                    if start >= num_subjs {
                        break;
                    }
                    let end = (start + chunk_size).min(num_subjs);

                    for s_idx in start..end {
                        src.decode_nt(s_idx, &mut nt_buf);
                        let s_nt_len = nt_buf.len();
                        if s_nt_len < 3 * (cfg.word_size as usize) {
                            continue;
                        }
                        pair_map.clear();

                        for &s_frame in &ALL_SUBJ_FRAMES {
                            simd::translate_frame(
                                &nt_buf,
                                s_frame,
                                &db_gcode.table,
                                &mut rc_scratch,
                                &mut s_aa,
                            );
                            if s_aa.len() < cfg.word_size as usize {
                                continue;
                            }
                            let nw = simd::encode_words(&s_aa, cfg.word_size, &mut s_words);
                            if nw == 0 {
                                continue;
                            }

                            raw_hsps.clear();
                            for blk in &q_index.blocks {
                                let off_s = blk.off_base as usize;
                                let ent_s = blk.ent_base as usize;
                                let bs_s = blk.bitset_base as usize;
                                let offsets = &q_index.all_offsets[off_s..off_s + tsize_plus_1];
                                let ent_len = offsets[q_index.table_size as usize] as usize;
                                let entries = &q_index.all_entries[ent_s..ent_s + ent_len];
                                let bitset = &q_index.all_bitsets[bs_s..bs_s + bs_words];

                                simd::scan_superblock(
                                    &q_index.q_concat,
                                    blk.q_base,
                                    offsets,
                                    entries,
                                    bitset,
                                    &s_aa,
                                    &s_words[..nw],
                                    0,
                                    cfg.word_size,
                                    window_size,
                                    xdrop_raw,
                                    global_min_raw,
                                    &mat.scores,
                                    &mut diag_buf,
                                    &mut diag_base,
                                    &mut scratch_hsps,
                                    &mut raw_hsps,
                                );
                            }

                            for raw in &raw_hsps {
                                if let Some((qi, hsp)) =
                                    materialize_hsp(raw, q_index, s_frame, &s_aa, mat)
                                {
                                    let qui = qi as usize;
                                    if hsp.raw_score >= q_stats[qui].min_raw {
                                        pair_map.entry(qui).or_default().push(hsp);
                                    }
                                }
                            }
                        }

                        for (qi, hsps) in pair_map.drain() {
                            if let Some(hit) = finalize_pair_hsps(
                                qi,
                                queries[qi].seq.len(),
                                s_idx as u32,
                                s_nt_len,
                                hsps,
                                &q_stats[qi],
                                cfg,
                                mat,
                                src,
                            ) {
                                local_hits.push((qi, hit));
                            }
                        }
                    }
                }
                local_hits
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker thread panicked"))
            .collect()
    });

    for vec in thread_results {
        for (qi, hit) in vec {
            per_query_hits[qi].push(hit);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_scan(
    cuda: &CudaBackend,
    q_index: &QueryIndex,
    queries: &[FastaRecord],
    q_stats: &[QueryStats],
    src: &SubjectSource,
    db_gcode: &GeneticCode,
    cfg: &CliArgs,
    mat: &ScoreMatrix,
    window_size: i32,
    xdrop_raw: i32,
    global_min_raw: i32,
    per_query_hits: &mut [Vec<SubjectHit>],
) -> Result<(), String> {
    cuda.set_matrix(&mat.scores)?;
    cuda.upload_queries(
        &q_index.q_concat,
        &q_index.blocks,
        &q_index.all_offsets,
        &q_index.all_entries,
        &q_index.all_bitsets,
        q_index.word_size,
        q_index.table_size,
        q_index.bitset_words,
    )?;

    let num_subjs = src.num_seqs();
    // Batch up to ~16M translated AA residues or 4096 subjects per GPU launch.
    // Long subject frames (e.g. multi-Mbp chromosomes) are tiled into <=16,000-word GPU tiles
    // with `window_size` overlap so all GPU SMs saturate with zero boundary loss and zero epoch scrubs!
    const BATCH_MAX_SUBJS: usize = 4096;
    const BATCH_MAX_AA: usize = 16 * 1024 * 1024;
    const GPU_TILE_WORDS: usize = 16000;
    let tile_ov = (window_size.max(0) as usize).min(1024);

    struct BatchFrameInfo {
        s_idx: u32,
        s_nt_len: usize,
        s_frame: i8,
        s_off: usize,
        s_len: usize,
    }

    let mut s_cursor = 0usize;
    let mut nt_buf = Vec::new();
    let mut rc_scratch = Vec::new();
    let mut aa_buf = Vec::new();
    let mut s_concat: Vec<u8> = Vec::new();
    let mut s_tiles_gpu: Vec<CudaSubjTileMeta> = Vec::new();
    let mut s_frames_info: Vec<BatchFrameInfo> = Vec::new();
    let mut raw_hsps: Vec<RawHsp> = Vec::new();

    while s_cursor < num_subjs {
        s_concat.clear();
        s_concat.push(AA_SENTINEL);
        s_tiles_gpu.clear();
        s_frames_info.clear();

        let mut subjs_in_batch = 0usize;
        while s_cursor < num_subjs && subjs_in_batch < BATCH_MAX_SUBJS {
            src.decode_nt(s_cursor, &mut nt_buf);
            let s_nt_len = nt_buf.len();
            if subjs_in_batch > 0 && s_concat.len() + 2 * s_nt_len + 16 > BATCH_MAX_AA {
                break;
            }
            if s_nt_len >= 3 * (cfg.word_size as usize) {
                for &s_frame in &ALL_SUBJ_FRAMES {
                    simd::translate_frame(&nt_buf, s_frame, &db_gcode.table, &mut rc_scratch, &mut aa_buf);
                    if aa_buf.len() < cfg.word_size as usize {
                        continue;
                    }
                    let s_off = s_concat.len();
                    let s_len = aa_buf.len();
                    let n_words = s_len - (cfg.word_size as usize) + 1;
                    let sf_idx = s_frames_info.len() as u32;
                    s_concat.extend_from_slice(&aa_buf);
                    s_concat.push(AA_SENTINEL);
                    s_frames_info.push(BatchFrameInfo {
                        s_idx: s_cursor as u32,
                        s_nt_len,
                        s_frame,
                        s_off,
                        s_len,
                    });

                    // Tile long subject frames into GPU_TILE_WORDS slices with tile_ov overlap
                    let mut pos = 0usize;
                    while pos < n_words {
                        let scan_start = if pos == 0 { 0 } else { pos.saturating_sub(tile_ov) };
                        let scan_end = (pos + GPU_TILE_WORDS).min(n_words);
                        s_tiles_gpu.push(CudaSubjTileMeta {
                            s_off: s_off as u32,
                            s_len: s_len as u32,
                            s_frame_idx: sf_idx,
                            scan_start: scan_start as u32,
                            scan_end: scan_end as u32,
                            _pad: 0,
                        });
                        pos += GPU_TILE_WORDS;
                    }
                }
            }
            s_cursor += 1;
            subjs_in_batch += 1;
        }

        if s_tiles_gpu.is_empty() {
            continue;
        }

        raw_hsps.clear();
        cuda.scan_batch(
            &s_concat,
            &s_tiles_gpu,
            window_size,
            xdrop_raw,
            global_min_raw,
            &mut raw_hsps,
        )?;

        if raw_hsps.is_empty() {
            continue;
        }

        // Group raw HSPs by (q_idx, s_idx)
        let mut grouped: HashMap<(usize, u32), (usize, Vec<ScoredHsp>)> = HashMap::new();
        for raw in &raw_hsps {
            let sf = &s_frames_info[raw.s_frame_idx as usize];
            let s_slice = &s_concat[sf.s_off..sf.s_off + sf.s_len];
            if let Some((qi, hsp)) = materialize_hsp(raw, q_index, sf.s_frame, s_slice, mat) {
                let qui = qi as usize;
                if hsp.raw_score >= q_stats[qui].min_raw {
                    let entry = grouped
                        .entry((qui, sf.s_idx))
                        .or_insert_with(|| (sf.s_nt_len, Vec::new()));
                    entry.1.push(hsp);
                }
            }
        }

        for ((qi, s_idx), (s_nt_len, hsps)) in grouped {
            if let Some(hit) = finalize_pair_hsps(
                qi,
                queries[qi].seq.len(),
                s_idx,
                s_nt_len,
                hsps,
                &q_stats[qi],
                cfg,
                mat,
                src,
            ) {
                per_query_hits[qi].push(hit);
            }
        }
    }

    Ok(())
}
