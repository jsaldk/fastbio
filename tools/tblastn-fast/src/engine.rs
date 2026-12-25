//! Unified clean-room translated BLAST search engine (`tblastn` and `blastx`) with
//! deterministic CPU SIMD (`AVX-512`/`AVX2`/`scalar`) and dual CUDA 13/12 GPU execution.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::align::{align_gapped_traceback_with_scratch, format_btop_and_seqs, AlignScratch};
use crate::alphabet::AA_SENTINEL;
use crate::blastdb::{BlastDb, DbType};
use crate::cli::{Config, DevicePref, Mode};
use crate::comp_stats::score_with_comp_stats;
use crate::cuda::{CudaBackend, GapTask};
use crate::fasta::{read_fasta, FastaRecord};
use crate::gencode::{frame_aa_to_nt_coords, genetic_code, GeneticCode};
use crate::lookup::{QueryPool, SPACED_SEEDS_4, SPACED_SEEDS_6};
use crate::matrix::{load_matrix, ScoreMatrix};
use crate::output::{write_outfmt7_footer, write_query_hits, FinalHsp};
use crate::seg::seg_mask;
use crate::simd::{self, RawHit};

const MAX_SUBJ_AA_CHUNK: usize = 96_000_000;
const CPU_SCAN_BLOCK: u32 = 131_072;

struct QueryUnit {
    orig_q_idx: usize,
    frame: i8,
    seq: Vec<u8>,
    search_space: f64,
    ungapped_cutoff: i32,
    gapped_cutoff: i32,
}

struct OrigQuery {
    id: String,
    title: String,
    orig_len: usize,
}

#[derive(Clone, Copy)]
struct SubjUnit {
    orig_oid: u32,
    orig_len: u32,
    frame: i8,
    seq_off: u32,
    seq_len: u32,
}

#[derive(Clone, Copy, Debug)]
struct CandidateSeed {
    q_unit: u32,
    s_unit: u32,
    q_start: u32,
    q_end: u32,
    s_start: u32,
    s_end: u32,
    seed_q: u32,
    seed_s: u32,
    u_score: i32,
}

enum SubjectStore {
    Db(BlastDb),
    Fasta {
        label: String,
        records: Vec<FastaRecord>,
        total_len: i64,
    },
}

impl SubjectStore {
    fn open(cfg: &Config) -> Result<Self, String> {
        let expected = match cfg.mode {
            Mode::Tblastn => DbType::Nucleotide,
            Mode::Blastx => DbType::Protein,
        };
        if let Some(ref db_name) = cfg.db {
            let db = BlastDb::open(db_name, expected)?;
            Ok(SubjectStore::Db(db))
        } else if let Some(ref subj_path) = cfg.subject {
            let is_nucl = cfg.mode == Mode::Tblastn;
            let records = read_fasta(subj_path, is_nucl)?;
            let total_len: i64 = records.iter().map(|r| r.seq.len() as i64).sum();
            Ok(SubjectStore::Fasta {
                label: subj_path.display().to_string(),
                records,
                total_len,
            })
        } else {
            Err("No subject database or file specified".into())
        }
    }

    fn label(&self) -> &str {
        match self {
            SubjectStore::Db(db) => &db.name,
            SubjectStore::Fasta { label, .. } => label,
        }
    }

    fn num_seqs(&self) -> usize {
        match self {
            SubjectStore::Db(db) => db.num_seqs,
            SubjectStore::Fasta { records, .. } => records.len(),
        }
    }

    fn total_length(&self) -> i64 {
        match self {
            SubjectStore::Db(db) => db.total_length,
            SubjectStore::Fasta { total_len, .. } => *total_len,
        }
    }

    fn seq_len(&self, oid: u32) -> usize {
        match self {
            SubjectStore::Db(db) => match db.db_type {
                DbType::Nucleotide => db.nucl_len(oid),
                DbType::Protein => db.prot_len(oid),
            },
            SubjectStore::Fasta { records, .. } => records[oid as usize].seq.len(),
        }
    }

    fn decode_seq(&self, oid: u32, out: &mut Vec<u8>) {
        match self {
            SubjectStore::Db(db) => match db.db_type {
                DbType::Nucleotide => db.decode_nucleotide(oid, out),
                DbType::Protein => db.decode_protein(oid, out),
            },
            SubjectStore::Fasta { records, .. } => {
                out.clear();
                out.extend_from_slice(&records[oid as usize].seq);
            }
        }
    }

    fn header_id_and_title(&self, oid: u32) -> (String, String) {
        match self {
            SubjectStore::Db(db) => db.header_id_and_title(oid),
            SubjectStore::Fasta { records, .. } => {
                let r = &records[oid as usize];
                (r.id.clone(), r.title.clone())
            }
        }
    }
}

pub fn print_info(cfg: &Config) -> String {
    let isa = simd::isa_name();
    let gpu_line = match CudaBackend::try_load(cfg.gpu_id) {
        Ok(b) => format!(
            "available ({}, sm_{}{}, {:.2} GiB VRAM, lib={})",
            b.device_name,
            b.cc_major,
            b.cc_minor,
            (b.vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            b.lib_path
        ),
        Err(e) => format!("unavailable ({e})"),
    };
    format!(
        "tblastn-fast {}\nCPU SIMD ISA: {}\nCUDA backend: {}\n",
        crate::cli::VERSION_STR,
        isa,
        gpu_line
    )
}

pub fn run(cfg: &Config) -> Result<(), String> {
    if cfg.show_info {
        print!("{}", print_info(cfg));
        return Ok(());
    }

    let verbose = std::env::var("TBLASTN_FAST_VERBOSE").ok().as_deref() == Some("1");
    let t0 = Instant::now();

    let matrix = load_matrix(&cfg.matrix, cfg.gap_open, cfg.gap_extend)?;
    let gcode = genetic_code(cfg.gencode)?;

    let mut gpu: Option<CudaBackend> = match cfg.device {
        DevicePref::Cpu => None,
        DevicePref::Auto => CudaBackend::try_load(cfg.gpu_id).ok(),
        DevicePref::Gpu => Some(
            CudaBackend::try_load(cfg.gpu_id)
                .map_err(|e| format!("--device gpu requested but CUDA initialization failed: {e}"))?,
        ),
    };
    if let Some(ref mut g) = gpu {
        g.set_matrix(&matrix.scores)?;
    }

    let subjects = SubjectStore::open(cfg)?;
    let query_is_nucl = cfg.mode == Mode::Blastx;
    let query_records = read_fasta(&cfg.query, query_is_nucl)?;

    let frames = cfg.strand.frames();
    let db_num_seqs = subjects.num_seqs() as i64;
    let db_aa_len = match cfg.mode {
        Mode::Tblastn => subjects.total_length() / 3,
        Mode::Blastx => subjects.total_length(),
    };

    let mut orig_queries: Vec<OrigQuery> = Vec::with_capacity(query_records.len());
    let mut q_units: Vec<QueryUnit> = Vec::new();

    for (q_idx, rec) in query_records.iter().enumerate() {
        orig_queries.push(OrigQuery {
            id: rec.id.clone(),
            title: rec.title.clone(),
            orig_len: rec.seq.len(),
        });

        match cfg.mode {
            Mode::Tblastn => {
                let m = rec.seq.len() as i64;
                let (_, _, sp) = matrix.effective_search_space(m, db_aa_len, db_num_seqs);
                let u_cut = matrix.ungapped_cutoff(rec.seq.len(), db_aa_len, cfg.evalue);
                let g_cut = matrix.gapped_cutoff(sp, cfg.evalue, cfg.comp_based_stats != 0);
                q_units.push(QueryUnit {
                    orig_q_idx: q_idx,
                    frame: 0,
                    seq: rec.seq.clone(),
                    search_space: sp,
                    ungapped_cutoff: u_cut,
                    gapped_cutoff: g_cut,
                });
            }
            Mode::Blastx => {
                let m = (rec.seq.len() / 3) as i64;
                let (_, _, sp) = matrix.effective_search_space(m, db_aa_len, db_num_seqs);
                let u_cut = matrix.ungapped_cutoff(rec.seq.len() / 3, db_aa_len, cfg.evalue);
                let g_cut = matrix.gapped_cutoff(sp, cfg.evalue, cfg.comp_based_stats != 0);
                for &fr in frames {
                    let phase = (fr.unsigned_abs() - 1) as usize;
                    let n_codons = rec.seq.len().saturating_sub(phase) / 3;
                    let mut aa = vec![0u8; n_codons];
                    if n_codons > 0 {
                        simd::translate_frame(&rec.seq, fr, &gcode.table, &mut aa);
                    }
                    q_units.push(QueryUnit {
                        orig_q_idx: q_idx,
                        frame: fr,
                        seq: aa,
                        search_space: sp,
                        ungapped_cutoff: u_cut,
                        gapped_cutoff: g_cut,
                    });
                }
            }
        }
    }

    let unmasked_seqs: Vec<Vec<u8>> = q_units.iter().map(|q| q.seq.clone()).collect();
    let masked_seqs: Vec<Vec<u8>> = if let Some(seg_p) = cfg.seg {
        unmasked_seqs.iter().map(|s| seg_mask(s, seg_p)).collect()
    } else {
        unmasked_seqs.clone()
    };
    let u_cutoffs: Vec<i32> = q_units.iter().map(|q| q.ungapped_cutoff).collect();

    // Use 4 optimal weight-6 spaced seeds by default (6 seeds if ultra-sensitive threshold < 12 or word_size == 2)
    let seed_masks: &[[u8; 6]] = if cfg.threshold < 12 || cfg.word_size == 2 {
        &SPACED_SEEDS_6
    } else {
        &SPACED_SEEDS_4
    };
    // Fast 6-position BLOSUM62 pre-filter tied smoothly to -threshold (default 13->16 tblastn, 12->15 blastx)
    let seed_score_min = (cfg.threshold + 3).clamp(10, 26);

    let q_pool = QueryPool::build(&unmasked_seqs, &masked_seqs, &u_cutoffs, seed_masks);

    // Upload query pool & all spaced seed tables ONCE to GPU
    if let Some(ref mut g) = gpu {
        g.upload_queries(&q_pool.concat_seq, &q_pool.pos_to_unit, &q_pool.unit_cutoffs)?;
        for (si, st) in q_pool.seeds.iter().enumerate() {
            g.upload_seed(si, &st.mask, &st.bitset, &st.offsets, &st.entries)?;
        }
    }

    let x_drop_ungap = ((cfg.xdrop_ungap * std::f64::consts::LN_2) / matrix.ungapped.lambda)
        .ceil() as i32;
    let x_drop_gap =
        ((cfg.xdrop_gap * std::f64::consts::LN_2) / matrix.gapped.lambda).ceil() as i32;
    let x_drop_gap_final =
        ((cfg.xdrop_gap_final * std::f64::consts::LN_2) / matrix.gapped.lambda).ceil() as i32;

    if verbose {
        eprintln!(
            "[tblastn-fast] setup {:.3}s | mode={} backend={} isa={} queries={} q_units={} seeds={} s6_min={} db_seqs={}",
            t0.elapsed().as_secs_f64(),
            cfg.mode.cli_name(),
            if gpu.is_some() { "gpu" } else { "cpu" },
            simd::isa_name(),
            orig_queries.len(),
            q_units.len(),
            q_pool.seeds.len(),
            seed_score_min,
            subjects.num_seqs(),
        );
    }

    let mut per_query_hsps: Vec<Vec<FinalHsp>> = vec![Vec::new(); orig_queries.len()];
    let total_oids = subjects.num_seqs();
    let mut oid_cursor = 0usize;
    let mut chunk_idx = 0usize;

    while oid_cursor < total_oids {
        let tc = Instant::now();
        let (next_oid, subj_concat, subj_units, gpu_ready) = pack_subject_chunk(
            cfg.mode,
            &subjects,
            oid_cursor,
            frames,
            &gcode,
            gpu.as_mut(),
            cfg.num_threads,
        )?;
        let t_pack = tc.elapsed().as_secs_f64();

        // Build fast lookup array of subject start offsets for O(log S) hit mapping
        let subj_offsets: Vec<u32> = subj_units.iter().map(|u| u.seq_off).collect();

        // Stage 1: Single-pass spaced-seed scan (GPU or CPU SIMD)
        let t_s1_start = Instant::now();
        let mut raw_hits: Vec<RawHit> = Vec::new();
        if let Some(ref mut g) = gpu {
            if !gpu_ready {
                g.upload_subjects(&subj_concat)?;
            }
            g.scan_all_seeds(
                q_pool.seeds.len(),
                seed_score_min,
                x_drop_ungap,
                &mut raw_hits,
            )?;
        } else {
            run_stage1_cpu(
                &subj_concat,
                &q_pool,
                &matrix.scores,
                seed_score_min,
                x_drop_ungap,
                cfg.num_threads,
                &mut raw_hits,
            );
        }
        let raw_count = raw_hits.len();
        let t_s1 = t_s1_start.elapsed().as_secs_f64();

        // Map raw hits to (q_unit, s_unit) & deduplicate deterministically in parallel
        let t_dd_start = Instant::now();
        let raw_seeds = map_raw_hits(
            &raw_hits,
            &q_pool,
            &subj_concat,
            &subj_offsets,
            &subj_units,
            &matrix,
            cfg.num_threads,
        );
        let dedup_seeds = deduplicate_stage1_seeds(raw_seeds, q_units.len(), cfg.num_threads);
        let t_dd = t_dd_start.elapsed().as_secs_f64();

        // Stage 2: Exact affine-gap X-drop score filter (GPU 2-tier or CPU)
        let t_s2_start = Instant::now();
        let passing_seeds = run_stage2_gapped_filter(
            &q_pool,
            &q_units,
            &subj_concat,
            &subj_units,
            &dedup_seeds,
            &matrix,
            x_drop_gap,
            gpu.as_mut(),
            cfg.num_threads,
        )?;
        let t_s2 = t_s2_start.elapsed().as_secs_f64();

        // Stage 3: Zero-malloc traceback + comp_based_stats + Karlin-Altschul
        let t_s3_start = Instant::now();
        let chunk_hsps = run_stage3_traceback(
            cfg,
            &orig_queries,
            &q_units,
            &subjects,
            &subj_concat,
            &subj_units,
            &passing_seeds,
            &matrix,
            x_drop_gap_final,
        );
        let t_s3 = t_s3_start.elapsed().as_secs_f64();

        for (q_idx, mut hsps) in chunk_hsps.into_iter().enumerate() {
            per_query_hsps[q_idx].append(&mut hsps);
        }

        if verbose {
            eprintln!(
                "[tblastn-fast] chunk {} oids [{}..{}) aa={} raw={} dedup={} pass={} | pack={:.3}s s1={:.3}s dd={:.3}s s2={:.3}s s3={:.3}s tot={:.3}s",
                chunk_idx,
                oid_cursor,
                next_oid,
                subj_concat.len(),
                raw_count,
                dedup_seeds.len(),
                passing_seeds.len(),
                t_pack,
                t_s1,
                t_dd,
                t_s2,
                t_s3,
                tc.elapsed().as_secs_f64()
            );
        }

        oid_cursor = next_oid;
        chunk_idx += 1;
    }

    let mut writer: Box<dyn Write> = match &cfg.out {
        Some(path) => {
            let f = File::create(path)
                .map_err(|e| format!("Cannot create output '{}': {e}", path.display()))?;
            Box::new(BufWriter::with_capacity(256 * 1024, f))
        }
        None => Box::new(BufWriter::with_capacity(256 * 1024, io::stdout().lock())),
    };

    for (q_idx, hsps) in per_query_hsps.into_iter().enumerate() {
        let final_hsps = finalize_query_hsps(hsps, &orig_queries[q_idx], cfg);
        write_query_hits(
            &mut writer,
            cfg.mode,
            subjects.label(),
            &orig_queries[q_idx].title,
            &cfg.outfmt,
            &final_hsps,
        )?;
    }

    if cfg.outfmt.kind == crate::output::OutFmtKind::Tabular7 {
        write_outfmt7_footer(&mut writer, orig_queries.len())?;
    }
    writer.flush().map_err(|e| format!("Write error: {e}"))?;

    if verbose {
        eprintln!("[tblastn-fast] total elapsed {:.3}s", t0.elapsed().as_secs_f64());
    }
    Ok(())
}

/// Returns `(next_oid, subj_concat, subj_units, gpu_already_uploaded)`.
fn pack_subject_chunk(
    mode: Mode,
    subjects: &SubjectStore,
    start_oid: usize,
    frames: &[i8],
    gcode: &GeneticCode,
    gpu: Option<&mut CudaBackend>,
    num_threads: usize,
) -> Result<(usize, Vec<u8>, Vec<SubjUnit>, bool), String> {
    let total_oids = subjects.num_seqs();
    let mut end_oid = start_oid;
    let mut est_aa = 0usize;

    while end_oid < total_oids {
        let l = subjects.seq_len(end_oid as u32);
        let add_aa = match mode {
            Mode::Tblastn => (l / 3 + 2) * frames.len(),
            Mode::Blastx => l + 2,
        };
        if end_oid > start_oid && est_aa + add_aa > MAX_SUBJ_AA_CHUNK {
            break;
        }
        est_aa += add_aa;
        end_oid += 1;
    }

    match mode {
        Mode::Blastx => {
            let mut subj_concat = Vec::with_capacity(est_aa + 4);
            subj_concat.push(AA_SENTINEL);
            let mut units = Vec::with_capacity(end_oid - start_oid);
            let mut tmp = Vec::new();
            for oid in start_oid..end_oid {
                subjects.decode_seq(oid as u32, &mut tmp);
                let seq_off = subj_concat.len() as u32;
                let seq_len = tmp.len() as u32;
                subj_concat.extend_from_slice(&tmp);
                subj_concat.push(AA_SENTINEL);
                units.push(SubjUnit {
                    orig_oid: oid as u32,
                    orig_len: seq_len,
                    frame: 0,
                    seq_off,
                    seq_len,
                });
            }
            Ok((end_oid, subj_concat, units, false))
        }
        Mode::Tblastn => {
            let n_seqs = end_oid - start_oid;
            let mut nt_concat: Vec<u8> = Vec::new();
            let mut nt_offsets: Vec<u32> = Vec::with_capacity(n_seqs);
            let mut nt_lens: Vec<u32> = Vec::with_capacity(n_seqs);
            let mut tmp = Vec::new();
            for oid in start_oid..end_oid {
                subjects.decode_seq(oid as u32, &mut tmp);
                nt_offsets.push(nt_concat.len() as u32);
                nt_lens.push(tmp.len() as u32);
                nt_concat.extend_from_slice(&tmp);
            }

            let mut units = Vec::with_capacity(n_seqs * frames.len());
            let mut out_aa_offsets = Vec::with_capacity(n_seqs * frames.len());
            let mut cursor = 1usize;
            for (local_i, &nt_len_u32) in nt_lens.iter().enumerate() {
                let nt_len = nt_len_u32 as usize;
                let oid = (start_oid + local_i) as u32;
                for &fr in frames {
                    let phase = (fr.unsigned_abs() - 1) as usize;
                    let aa_len = nt_len.saturating_sub(phase) / 3;
                    out_aa_offsets.push(cursor as u32);
                    units.push(SubjUnit {
                        orig_oid: oid,
                        orig_len: nt_len_u32,
                        frame: fr,
                        seq_off: cursor as u32,
                        seq_len: aa_len as u32,
                    });
                    cursor += aa_len + 1;
                }
            }

            let mut subj_concat = vec![AA_SENTINEL; cursor];
            let total_tasks = n_seqs * frames.len();
            let can_gpu_translate = gpu.is_some() && total_tasks <= 65535 && !nt_concat.is_empty();

            if can_gpu_translate {
                let g = gpu.unwrap();
                g.translate_subjects(
                    &nt_concat,
                    &nt_offsets,
                    &nt_lens,
                    frames,
                    &gcode.table,
                    &mut subj_concat,
                    &out_aa_offsets,
                )?;
                Ok((end_oid, subj_concat, units, true))
            } else {
                let n_workers = num_threads.min(total_tasks).max(1);
                if n_workers == 1 {
                    for task_id in 0..total_tasks {
                        let seq_i = task_id / frames.len();
                        let fr = frames[task_id % frames.len()];
                        let nt_off = nt_offsets[seq_i] as usize;
                        let nt_len = nt_lens[seq_i] as usize;
                        let aa_off = out_aa_offsets[task_id] as usize;
                        let aa_len = units[task_id].seq_len as usize;
                        if aa_len > 0 {
                            simd::translate_frame(
                                &nt_concat[nt_off..nt_off + nt_len],
                                fr,
                                &gcode.table,
                                &mut subj_concat[aa_off..aa_off + aa_len],
                            );
                        }
                    }
                } else {
                    let base_ptr = subj_concat.as_mut_ptr() as usize;
                    let next_task = AtomicUsize::new(0);
                    std::thread::scope(|s| {
                        for _ in 0..n_workers {
                            s.spawn(|| loop {
                                let task_id = next_task.fetch_add(1, Ordering::Relaxed);
                                if task_id >= total_tasks {
                                    break;
                                }
                                let seq_i = task_id / frames.len();
                                let fr = frames[task_id % frames.len()];
                                let nt_off = nt_offsets[seq_i] as usize;
                                let nt_len = nt_lens[seq_i] as usize;
                                let aa_off = out_aa_offsets[task_id] as usize;
                                let aa_len = units[task_id].seq_len as usize;
                                if aa_len > 0 {
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_ptr as *mut u8).add(aa_off),
                                            aa_len,
                                        )
                                    };
                                    simd::translate_frame(
                                        &nt_concat[nt_off..nt_off + nt_len],
                                        fr,
                                        &gcode.table,
                                        dst,
                                    );
                                }
                            });
                        }
                    });
                }
                Ok((end_oid, subj_concat, units, false))
            }
        }
    }
}

fn run_stage1_cpu(
    subj_concat: &[u8],
    q_pool: &QueryPool,
    matrix_scores: &[i8],
    seed_score_min: i32,
    x_drop_ungap: i32,
    num_threads: usize,
    out_hits: &mut Vec<RawHit>,
) {
    let n = subj_concat.len();
    if n < 6 || q_pool.seeds.is_empty() {
        return;
    }

    // Parallel SIMD conversion of subj_concat -> subj_a10
    let mut subj_a10 = vec![0u8; n];
    let n_conv = num_threads.clamp(1, 16);
    if n_conv == 1 || n < 65536 {
        simd::convert_a10(subj_concat, &mut subj_a10);
    } else {
        let chunk = n.div_ceil(n_conv);
        let dst_ptr = subj_a10.as_mut_ptr() as usize;
        std::thread::scope(|scope| {
            for t in 0..n_conv {
                let s = t * chunk;
                if s >= n {
                    break;
                }
                let e = (s + chunk).min(n);
                scope.spawn(move || {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((dst_ptr as *mut u8).add(s), e - s)
                    };
                    simd::convert_a10(&subj_concat[s..e], dst);
                });
            }
        });
    }

    // Build fine-grained (pos_begin, pos_end) blocks grouped so each thread scans
    // all seeds against the same L2-hot slice of subj_a10 + subj_concat.
    let mut tasks: Vec<(u32, u32)> = Vec::new();
    let max_span = q_pool.seeds.iter().map(|s| s.span).max().unwrap_or(6) as usize;
    let mut p = 0u32;
    let total_pos = n as u32;
    while p < total_pos {
        let pe = (p + CPU_SCAN_BLOCK).min(total_pos);
        if (p as usize) + max_span <= n || q_pool.seeds.iter().any(|s| (p as usize) + (s.span as usize) <= n) {
            tasks.push((p, pe));
        }
        p = pe;
    }
    if tasks.is_empty() {
        return;
    }

    let n_workers = num_threads.min(tasks.len()).max(1);
    if n_workers == 1 {
        let mut buf = Vec::new();
        for &(pb, pe) in &tasks {
            for st in &q_pool.seeds {
                let span = st.span as usize;
                if n < span {
                    continue;
                }
                let pos_limit = (n - span + 1) as u32;
                let end = pe.min(pos_limit);
                if pb >= end {
                    continue;
                }
                simd::scan_spaced_seed(
                    subj_concat,
                    &subj_a10,
                    pb,
                    end,
                    &st.mask,
                    &q_pool.concat_seq,
                    &q_pool.pos_to_unit,
                    &q_pool.unit_cutoffs,
                    &st.bitset,
                    &st.offsets,
                    &st.entries,
                    matrix_scores,
                    seed_score_min,
                    x_drop_ungap,
                    &mut buf,
                );
                out_hits.extend_from_slice(&buf);
            }
        }
        return;
    }

    let next_task = AtomicUsize::new(0);
    let mut thread_hits: Vec<Vec<RawHit>> = vec![Vec::new(); n_workers];
    let subj_a10_ref = &subj_a10;
    let tasks_ref = &tasks;

    std::thread::scope(|scope| {
        for slot in &mut thread_hits {
            let next_ref = &next_task;
            scope.spawn(move || {
                let mut buf = Vec::new();
                loop {
                    let ti = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ti >= tasks_ref.len() {
                        break;
                    }
                    let (pb, pe) = tasks_ref[ti];
                    for st in &q_pool.seeds {
                        let span = st.span as usize;
                        if n < span {
                            continue;
                        }
                        let pos_limit = (n - span + 1) as u32;
                        let end = pe.min(pos_limit);
                        if pb >= end {
                            continue;
                        }
                        simd::scan_spaced_seed(
                            subj_concat,
                            subj_a10_ref,
                            pb,
                            end,
                            &st.mask,
                            &q_pool.concat_seq,
                            &q_pool.pos_to_unit,
                            &q_pool.unit_cutoffs,
                            &st.bitset,
                            &st.offsets,
                            &st.entries,
                            matrix_scores,
                            seed_score_min,
                            x_drop_ungap,
                            &mut buf,
                        );
                        slot.extend_from_slice(&buf);
                    }
                }
            });
        }
    });

    for mut v in thread_hits {
        out_hits.append(&mut v);
    }
}

/// Pick the center of the highest-scoring 9-residue window inside an ungapped HSP
/// so bidirectional gapped alignment starts on a solid conserved match instead of a gap/mismatch.
#[inline]
fn pick_best_seed_center(
    q_seq: &[u8],
    s_seq: &[u8],
    q_start: u32,
    q_end: u32,
    s_start: u32,
    matrix: &ScoreMatrix,
) -> (u32, u32) {
    let len = q_end.saturating_sub(q_start) as usize;
    if len <= 11 {
        let mid = (len / 2) as u32;
        return (q_start + mid, s_start + mid);
    }
    let w = 9usize;
    let qs = q_start as usize;
    let ss = s_start as usize;
    let mut sum = 0i32;
    for k in 0..w {
        sum += matrix.score(q_seq[qs + k], s_seq[ss + k]);
    }
    let mut best_sum = sum;
    let mut best_pos = 0usize;
    for k in w..len {
        sum += matrix.score(q_seq[qs + k], s_seq[ss + k])
            - matrix.score(q_seq[qs + k - w], s_seq[ss + k - w]);
        if sum > best_sum {
            best_sum = sum;
            best_pos = k + 1 - w;
        }
    }
    let off = (best_pos + w / 2) as u32;
    (q_start + off, s_start + off)
}

fn map_raw_hits(
    raw_hits: &[RawHit],
    q_pool: &QueryPool,
    subj_concat: &[u8],
    subj_offsets: &[u32],
    subj_units: &[SubjUnit],
    matrix: &ScoreMatrix,
    num_threads: usize,
) -> Vec<CandidateSeed> {
    let map_slice = |slice: &[RawHit]| -> Vec<CandidateSeed> {
        let mut out = Vec::with_capacity(slice.len());
        for h in slice {
            let q_unit = q_pool.pos_to_unit[h.q_pos as usize];
            if q_unit == u32::MAX {
                continue;
            }
            let q_base = q_pool.unit_offsets[q_unit as usize];
            let s_unit = subj_offsets.partition_point(|&o| o <= h.s_pos).saturating_sub(1);
            let su = subj_units[s_unit];
            let s_base = su.seq_off;
            if h.s_pos < s_base || h.s_pos >= s_base + su.seq_len {
                continue;
            }
            let q_start = h.q_start.saturating_sub(q_base);
            let q_end = h.q_end.saturating_sub(q_base);
            let s_start = h.s_start.saturating_sub(s_base);
            let s_end = h.s_end.saturating_sub(s_base);
            let q_len = q_pool.unit_lens[q_unit as usize] as usize;
            let q_slice = &q_pool.concat_seq[q_base as usize..q_base as usize + q_len];
            let s_slice = &subj_concat[s_base as usize..(s_base + su.seq_len) as usize];
            let (seed_q, seed_s) = pick_best_seed_center(q_slice, s_slice, q_start, q_end, s_start, matrix);
            out.push(CandidateSeed {
                q_unit,
                s_unit: s_unit as u32,
                q_start,
                q_end,
                s_start,
                s_end,
                seed_q,
                seed_s,
                u_score: h.score,
            });
        }
        out
    };

    let n_workers = num_threads.clamp(1, 16);
    if n_workers == 1 || raw_hits.len() < 32768 {
        return map_slice(raw_hits);
    }
    let chunk = raw_hits.len().div_ceil(n_workers);
    let mut parts: Vec<Vec<CandidateSeed>> = vec![Vec::new(); n_workers];
    std::thread::scope(|scope| {
        for (t, slot) in parts.iter_mut().enumerate() {
            let s = t * chunk;
            if s >= raw_hits.len() {
                break;
            }
            let e = (s + chunk).min(raw_hits.len());
            let sub = &raw_hits[s..e];
            scope.spawn(move || {
                *slot = map_slice(sub);
            });
        }
    });
    let total: usize = parts.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total);
    for mut p in parts {
        out.append(&mut p);
    }
    out
}

fn deduplicate_stage1_seeds(
    seeds: Vec<CandidateSeed>,
    num_q_units: usize,
    num_threads: usize,
) -> Vec<CandidateSeed> {
    if seeds.is_empty() {
        return seeds;
    }
    let mut buckets: Vec<Vec<CandidateSeed>> = vec![Vec::new(); num_q_units];
    for s in seeds {
        buckets[s.q_unit as usize].push(s);
    }

    let dedup_one = |b: &mut Vec<CandidateSeed>| {
        if b.is_empty() {
            return;
        }
        b.sort_unstable_by(|a, b| {
            a.s_unit
                .cmp(&b.s_unit)
                .then_with(|| b.u_score.cmp(&a.u_score))
                .then_with(|| a.q_start.cmp(&b.q_start))
                .then_with(|| a.s_start.cmp(&b.s_start))
                .then_with(|| a.q_end.cmp(&b.q_end))
                .then_with(|| a.s_end.cmp(&b.s_end))
        });

        let mut kept: Vec<CandidateSeed> = Vec::with_capacity(b.len() / 2 + 8);
        let mut i = 0usize;
        while i < b.len() {
            let su = b[i].s_unit;
            let group_start = kept.len();
            while i < b.len() && b[i].s_unit == su {
                let cand = b[i];
                i += 1;
                let mut subsumed = false;
                for k in &kept[group_start..] {
                    let q_ov = cand.q_end.min(k.q_end).saturating_sub(cand.q_start.max(k.q_start));
                    let s_ov = cand.s_end.min(k.s_end).saturating_sub(cand.s_start.max(k.s_start));
                    let diag_diff = ((cand.s_start as i64 - cand.q_start as i64)
                        - (k.s_start as i64 - k.q_start as i64))
                        .abs();
                    if q_ov > 0 && s_ov > 0 && diag_diff <= 24 {
                        subsumed = true;
                        break;
                    }
                }
                if !subsumed {
                    kept.push(cand);
                }
            }
        }
        *b = kept;
    };

    let n_workers = num_threads.min(num_q_units).max(1);
    if n_workers == 1 {
        for b in &mut buckets {
            dedup_one(b);
        }
    } else {
        let next_q = AtomicUsize::new(0);
        let ptr = buckets.as_mut_ptr() as usize;
        std::thread::scope(|scope| {
            for _ in 0..n_workers {
                let next_ref = &next_q;
                scope.spawn(move || loop {
                    let qi = next_ref.fetch_add(1, Ordering::Relaxed);
                    if qi >= num_q_units {
                        break;
                    }
                    let b = unsafe { &mut *(ptr as *mut Vec<CandidateSeed>).add(qi) };
                    dedup_one(b);
                });
            }
        });
    }

    let total: usize = buckets.iter().map(|b| b.len()).sum();
    let mut out = Vec::with_capacity(total);
    for mut b in buckets {
        out.append(&mut b);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_stage2_gapped_filter(
    q_pool: &QueryPool,
    q_units: &[QueryUnit],
    subj_concat: &[u8],
    subj_units: &[SubjUnit],
    seeds: &[CandidateSeed],
    matrix: &ScoreMatrix,
    x_drop_gap: i32,
    gpu: Option<&mut CudaBackend>,
    num_threads: usize,
) -> Result<Vec<(CandidateSeed, i32)>, String> {
    if seeds.is_empty() {
        return Ok(Vec::new());
    }

    let mut scores = vec![0i32; seeds.len()];

    if let Some(g) = gpu {
        let tasks: Vec<GapTask> = seeds
            .iter()
            .map(|s| {
                let qu = &q_units[s.q_unit as usize];
                let su = &subj_units[s.s_unit as usize];
                GapTask {
                    q_off: q_pool.unit_offsets[s.q_unit as usize],
                    q_len: qu.seq.len() as u32,
                    s_off: su.seq_off,
                    s_len: su.seq_len,
                    seed_q: s.seed_q,
                    seed_s: s.seed_s,
                    cutoff: qu.gapped_cutoff,
                    _pad: 0,
                }
            })
            .collect();
        g.gapped_score_batch(
            &tasks,
            matrix.gap_open,
            matrix.gap_extend,
            x_drop_gap,
            &mut scores,
        )?;
        let mut sh = Vec::new();
        let mut se = Vec::new();
        for (i, sc) in scores.iter_mut().enumerate() {
            if *sc == i32::MIN {
                let s = &seeds[i];
                let qu = &q_units[s.q_unit as usize];
                let su = &subj_units[s.s_unit as usize];
                let s_seq = &subj_concat[su.seq_off as usize..(su.seq_off + su.seq_len) as usize];
                let left = simd::gapped_half_score(
                    &qu.seq,
                    s.seed_q as usize,
                    s_seq,
                    s.seed_s as usize,
                    -1,
                    &matrix.scores,
                    matrix.gap_open,
                    matrix.gap_extend,
                    x_drop_gap,
                    &mut sh,
                    &mut se,
                );
                let right = simd::gapped_half_score(
                    &qu.seq,
                    s.seed_q as usize,
                    s_seq,
                    s.seed_s as usize,
                    1,
                    &matrix.scores,
                    matrix.gap_open,
                    matrix.gap_extend,
                    x_drop_gap,
                    &mut sh,
                    &mut se,
                );
                *sc = left + right;
            }
        }
    } else {
        let n_workers = num_threads.min(seeds.len()).max(1);
        if n_workers == 1 {
            let mut sh = Vec::new();
            let mut se = Vec::new();
            for (i, s) in seeds.iter().enumerate() {
                let qu = &q_units[s.q_unit as usize];
                let su = &subj_units[s.s_unit as usize];
                let s_seq = &subj_concat[su.seq_off as usize..(su.seq_off + su.seq_len) as usize];
                let left = simd::gapped_half_score(
                    &qu.seq,
                    s.seed_q as usize,
                    s_seq,
                    s.seed_s as usize,
                    -1,
                    &matrix.scores,
                    matrix.gap_open,
                    matrix.gap_extend,
                    x_drop_gap,
                    &mut sh,
                    &mut se,
                );
                let right = simd::gapped_half_score(
                    &qu.seq,
                    s.seed_q as usize,
                    s_seq,
                    s.seed_s as usize,
                    1,
                    &matrix.scores,
                    matrix.gap_open,
                    matrix.gap_extend,
                    x_drop_gap,
                    &mut sh,
                    &mut se,
                );
                scores[i] = left + right;
            }
        } else {
            let next_i = AtomicUsize::new(0);
            let sc_ptr = scores.as_mut_ptr() as usize;
            std::thread::scope(|scope| {
                for _ in 0..n_workers {
                    let next_ref = &next_i;
                    scope.spawn(move || {
                        let mut sh = Vec::new();
                        let mut se = Vec::new();
                        loop {
                            let i = next_ref.fetch_add(1, Ordering::Relaxed);
                            if i >= seeds.len() {
                                break;
                            }
                            let s = &seeds[i];
                            let qu = &q_units[s.q_unit as usize];
                            let su = &subj_units[s.s_unit as usize];
                            let s_seq = &subj_concat
                                [su.seq_off as usize..(su.seq_off + su.seq_len) as usize];
                            let left = simd::gapped_half_score(
                                &qu.seq,
                                s.seed_q as usize,
                                s_seq,
                                s.seed_s as usize,
                                -1,
                                &matrix.scores,
                                matrix.gap_open,
                                matrix.gap_extend,
                                x_drop_gap,
                                &mut sh,
                                &mut se,
                            );
                            let right = simd::gapped_half_score(
                                &qu.seq,
                                s.seed_q as usize,
                                s_seq,
                                s.seed_s as usize,
                                1,
                                &matrix.scores,
                                matrix.gap_open,
                                matrix.gap_extend,
                                x_drop_gap,
                                &mut sh,
                                &mut se,
                            );
                            unsafe {
                                *(sc_ptr as *mut i32).add(i) = left + right;
                            }
                        }
                    });
                }
            });
        }
    }

    let mut passing = Vec::new();
    for (s, sc) in seeds.iter().zip(scores.into_iter()) {
        if sc >= q_units[s.q_unit as usize].gapped_cutoff {
            passing.push((*s, sc));
        }
    }
    Ok(passing)
}

#[allow(clippy::too_many_arguments)]
fn run_stage3_traceback(
    cfg: &Config,
    orig_queries: &[OrigQuery],
    q_units: &[QueryUnit],
    subjects: &SubjectStore,
    subj_concat: &[u8],
    subj_units: &[SubjUnit],
    passing: &[(CandidateSeed, i32)],
    matrix: &ScoreMatrix,
    x_drop_gap_final: i32,
) -> Vec<Vec<FinalHsp>> {
    let mut per_query: Vec<Vec<FinalHsp>> = vec![Vec::new(); orig_queries.len()];
    if passing.is_empty() {
        return per_query;
    }

    let mut by_q: Vec<Vec<(CandidateSeed, i32)>> = vec![Vec::new(); orig_queries.len()];
    for &(seed, sc) in passing {
        let orig_q = q_units[seed.q_unit as usize].orig_q_idx;
        by_q[orig_q].push((seed, sc));
    }

    let n_workers = cfg.num_threads.min(orig_queries.len()).max(1);
    let next_q = AtomicUsize::new(0);
    let out_ptr = per_query.as_mut_ptr() as usize;
    let max_targets_tb = (cfg.max_target_seqs * 2).max(100);

    std::thread::scope(|scope| {
        for _ in 0..n_workers {
            let next_ref = &next_q;
            let by_q_ref = &by_q;
            scope.spawn(move || {
                let mut hdr_cache: HashMap<u32, (String, String)> = HashMap::new();
                let mut scratch = AlignScratch::default();
                let mut seen_subjs: HashSet<u32> = HashSet::new();
                type TracedSpanMap = HashMap<(u32, u32), Vec<(usize, usize, usize, usize)>>;
                let mut traced_spans: TracedSpanMap = HashMap::new();
                let mut cands: Vec<(CandidateSeed, i32)> = Vec::new();
                loop {
                    let q_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if q_idx >= orig_queries.len() {
                        break;
                    }
                    cands.clear();
                    cands.extend_from_slice(&by_q_ref[q_idx]);
                    if cands.is_empty() {
                        continue;
                    }
                    cands.sort_unstable_by(|a, b| {
                        b.1.cmp(&a.1)
                            .then_with(|| a.0.s_unit.cmp(&b.0.s_unit))
                            .then_with(|| a.0.q_unit.cmp(&b.0.q_unit))
                            .then_with(|| a.0.seed_q.cmp(&b.0.seed_q))
                            .then_with(|| a.0.seed_s.cmp(&b.0.seed_s))
                    });

                    let oq = &orig_queries[q_idx];
                    let mut q_hsps: Vec<FinalHsp> = Vec::new();
                    seen_subjs.clear();
                    traced_spans.clear();

                    for &(seed, _) in &cands {
                        let su = &subj_units[seed.s_unit as usize];
                        if !seen_subjs.contains(&su.orig_oid) {
                            if seen_subjs.len() >= max_targets_tb {
                                continue;
                            }
                            seen_subjs.insert(su.orig_oid);
                        }

                        let key = (seed.q_unit, seed.s_unit);
                        if let Some(spans) = traced_spans.get(&key) {
                            let sq = seed.seed_q as usize;
                            let ss = seed.seed_s as usize;
                            if spans
                                .iter()
                                .any(|&(qs, qe, s0, s1)| sq >= qs && sq < qe && ss >= s0 && ss < s1)
                            {
                                continue;
                            }
                        }

                        let qu = &q_units[seed.q_unit as usize];
                        let s_seq =
                            &subj_concat[su.seq_off as usize..(su.seq_off + su.seq_len) as usize];

                        let aln = align_gapped_traceback_with_scratch(
                            &qu.seq,
                            s_seq,
                            seed.seed_q as usize,
                            seed.seed_s as usize,
                            matrix,
                            x_drop_gap_final,
                            &mut scratch,
                        );
                        if aln.align_len == 0 || aln.raw_score <= 0 {
                            continue;
                        }
                        traced_spans.entry(key).or_default().push((
                            aln.q_start,
                            aln.q_end,
                            aln.s_start,
                            aln.s_end,
                        ));

                        let sw_lo = aln.s_start.saturating_sub(20);
                        let sw_hi = (aln.s_end + 20).min(s_seq.len());
                        let (bitscore, evalue) = score_with_comp_stats(
                            aln.raw_score,
                            &qu.seq,
                            &s_seq[sw_lo..sw_hi],
                            matrix,
                            qu.search_space,
                            cfg.comp_based_stats,
                        );
                        if evalue > cfg.evalue {
                            continue;
                        }

                        let (qstart, qend, sstart, send, qframe, sframe, qcovhsp) = match cfg.mode {
                            Mode::Tblastn => {
                                let qs = aln.q_start + 1;
                                let qe = aln.q_end;
                                let (ss, se) = frame_aa_to_nt_coords(
                                    su.orig_len as usize,
                                    su.frame,
                                    aln.s_start,
                                    aln.s_end,
                                );
                                let qh = ((aln.q_end - aln.q_start) as f64 * 100.0
                                    / (oq.orig_len.max(1) as f64))
                                    .round() as usize;
                                (qs, qe, ss, se, 0i8, su.frame, qh)
                            }
                            Mode::Blastx => {
                                let (qs, qe) = frame_aa_to_nt_coords(
                                    oq.orig_len,
                                    qu.frame,
                                    aln.q_start,
                                    aln.q_end,
                                );
                                let ss = aln.s_start + 1;
                                let se = aln.s_end;
                                let qh = ((aln.q_end - aln.q_start) as f64 * 100.0
                                    / (oq.orig_len.max(1) as f64))
                                    .round() as usize;
                                (qs, qe, ss, se, qu.frame, 0i8, qh)
                            }
                        };

                        let (btop, qseq, sseq) = format_btop_and_seqs(
                            &qu.seq,
                            s_seq,
                            &aln,
                            cfg.outfmt.need_btop,
                            cfg.outfmt.need_seqs,
                        );
                        let (sseqid, stitle) = hdr_cache
                            .entry(su.orig_oid)
                            .or_insert_with(|| subjects.header_id_and_title(su.orig_oid))
                            .clone();

                        let pident = 100.0 * (aln.nident as f64) / (aln.align_len as f64);

                        q_hsps.push(FinalHsp {
                            qseqid: oq.id.clone(),
                            qtitle: oq.title.clone(),
                            sseqid,
                            stitle,
                            pident,
                            length: aln.align_len,
                            nident: aln.nident,
                            positive: aln.positive,
                            mismatch: aln.mismatch,
                            gapopen: aln.gapopen,
                            gaps: aln.gaps,
                            qstart,
                            qend,
                            sstart,
                            send,
                            evalue,
                            bitscore,
                            score: aln.raw_score,
                            qlen: oq.orig_len,
                            slen: su.orig_len as usize,
                            qframe,
                            sframe,
                            qcovs: 0,
                            qcovhsp,
                            btop,
                            qseq,
                            sseq,
                            subj_oid: su.orig_oid,
                        });
                    }

                    unsafe {
                        *(out_ptr as *mut Vec<FinalHsp>).add(q_idx) = q_hsps;
                    }
                }
            });
        }
    });

    per_query
}

fn finalize_query_hsps(hsps: Vec<FinalHsp>, oq: &OrigQuery, cfg: &Config) -> Vec<FinalHsp> {
    if hsps.is_empty() {
        return hsps;
    }

    let mut by_subj: HashMap<u32, Vec<FinalHsp>> = HashMap::new();
    for h in hsps {
        by_subj.entry(h.subj_oid).or_default().push(h);
    }

    let mut subj_groups: Vec<(u32, f64, f64, i32, Vec<FinalHsp>)> =
        Vec::with_capacity(by_subj.len());

    for (oid, mut group) in by_subj {
        group.sort_by(|a, b| {
            a.evalue
                .total_cmp(&b.evalue)
                .then_with(|| b.bitscore.total_cmp(&a.bitscore))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.qstart.cmp(&b.qstart))
                .then_with(|| a.sstart.cmp(&b.sstart))
                .then_with(|| a.qframe.cmp(&b.qframe))
                .then_with(|| a.sframe.cmp(&b.sframe))
        });

        let mut kept: Vec<FinalHsp> = Vec::new();
        for cand in group {
            let cq_lo = cand.qstart.min(cand.qend);
            let cq_hi = cand.qstart.max(cand.qend);
            let cs_lo = cand.sstart.min(cand.send);
            let cs_hi = cand.sstart.max(cand.send);
            let mut dup = false;
            for k in &kept {
                if k.qframe != cand.qframe || k.sframe != cand.sframe {
                    continue;
                }
                let kq_lo = k.qstart.min(k.qend);
                let kq_hi = k.qstart.max(k.qend);
                let ks_lo = k.sstart.min(k.send);
                let ks_hi = k.sstart.max(k.send);

                let q_ov = cq_hi.min(kq_hi).saturating_sub(cq_lo.max(kq_lo));
                let s_ov = cs_hi.min(ks_hi).saturating_sub(cs_lo.max(ks_lo));
                let min_q = (cq_hi - cq_lo + 1).min(kq_hi - kq_lo + 1);
                let min_s = (cs_hi - cs_lo + 1).min(ks_hi - ks_lo + 1);
                if q_ov * 2 >= min_q && s_ov * 2 >= min_s {
                    dup = true;
                    break;
                }
            }
            if !dup {
                kept.push(cand);
                if let Some(mh) = cfg.max_hsps {
                    if kept.len() >= mh {
                        break;
                    }
                }
            }
        }

        if kept.is_empty() {
            continue;
        }

        let mut intervals: Vec<(usize, usize)> = kept
            .iter()
            .map(|h| (h.qstart.min(h.qend), h.qstart.max(h.qend)))
            .collect();
        intervals.sort_unstable();
        let mut covered = 0usize;
        let mut cur_lo = intervals[0].0;
        let mut cur_hi = intervals[0].1;
        for &(lo, hi) in &intervals[1..] {
            if lo <= cur_hi + 1 {
                cur_hi = cur_hi.max(hi);
            } else {
                covered += cur_hi - cur_lo + 1;
                cur_lo = lo;
                cur_hi = hi;
            }
        }
        covered += cur_hi - cur_lo + 1;
        let qcovs = ((covered as f64) * 100.0 / (oq.orig_len.max(1) as f64))
            .round()
            .min(100.0) as usize;
        for h in &mut kept {
            h.qcovs = qcovs;
        }

        let best_e = kept[0].evalue;
        let best_b = kept[0].bitscore;
        let best_s = kept[0].score;
        subj_groups.push((oid, best_e, best_b, best_s, kept));
    }

    subj_groups.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.0.cmp(&b.0))
    });
    if subj_groups.len() > cfg.max_target_seqs {
        subj_groups.truncate(cfg.max_target_seqs);
    }

    let mut out = Vec::new();
    for (_, _, _, _, mut g) in subj_groups {
        out.append(&mut g);
    }
    out
}
