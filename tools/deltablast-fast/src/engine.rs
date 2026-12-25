//! Two-stage DELTA-BLAST search engine:
//! - Stage 1: Parallel RPS-BLAST conserved domain lookup against `-rpsdb`
//! - Stage 1.5: Domain-guided PSSM construction (Boratyn et al. 2012) with BLOSUM fallback
//! - Stage 2: Persistent-DB multi-query L1D direct-cell CPU SIMD + optional dual CUDA 13/12
//!   PSSM-to-protein database search + optional multi-iteration PSI-BLAST (`-num_iterations >= 2`)
//!
//! Guarantees 100% byte-exact determinism across:
//!   CPU 1t == CPU Nt == scalar == AVX2 == AVX-512 == oversubscribed == GPU CU13 == GPU CU12

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::align::{
    align_pssm_traceback_with_scratch, format_btop_and_seqs, format_pairwise_strings, AlignScratch,
    AlignmentResult,
};
use crate::alphabet::AA_SENTINEL;
use crate::blastdb::BlastProtDb;
use crate::cli::{Config, DevicePref};
use crate::comp_stats::PssmCompCache;
use crate::cuda::{CudaBackend, GapTask};
use crate::fasta::read_protein_fasta;
use crate::lookup::{PssmLookup, NUM_KMER_BUCKETS};
use crate::matrix::{load_matrix, ScoreMatrix};
use crate::output::{
    write_domain_hits_section, write_iteration_hits, write_outfmt7_footer, write_pairwise_header,
    FinalHsp, OutFmtKind,
};
use crate::pssm::Pssm;
use crate::rps_search::{search_domains_batch, RpsDomainHit, RpsLookupIndex};
use crate::rpsdb::RpsDb;
use crate::seg::seg_mask;
use crate::simd::{self, GroupHit, RawHit};

enum TargetMeta {
    BlastDb(BlastProtDb),
    Fasta { ids: Vec<String>, titles: Vec<String> },
}

/// Persistent decoded protein target database shared across ALL queries and ALL iterations.
struct TargetDb {
    label: String,
    meta: TargetMeta,
    subj_concat: Vec<u8>,
    subj_offsets: Vec<u32>,
    subj_lens: Vec<u32>,
    total_length: i64,
    num_seqs: usize,
    chunk_bounds: Vec<u32>,
}

impl TargetDb {
    fn open(cfg: &Config) -> Result<Self, String> {
        if let Some(ref db_name) = cfg.db {
            let bdb = BlastProtDb::open(db_name)?;
            let num_seqs = bdb.num_seqs;
            let mut subj_offsets = Vec::with_capacity(num_seqs);
            let mut subj_lens = Vec::with_capacity(num_seqs);

            let mut total_bytes: usize = 0;
            for v in &bdb.vols {
                total_bytes += v.raw_psq().len().max(1);
            }
            if total_bytes > u32::MAX as usize {
                return Err(format!(
                    "Target database '{}' exceeds 4 GiB contiguous buffer limit ({total_bytes} bytes)",
                    db_name
                ));
            }
            let mut subj_concat = vec![AA_SENTINEL; total_bytes];

            let mut vol_byte_base = 0usize;
            for v in &bdb.vols {
                let raw = v.raw_psq();
                if !raw.is_empty() {
                    let dst = &mut subj_concat[vol_byte_base..vol_byte_base + raw.len()];
                    decode_psq_parallel(raw, dst, cfg.num_threads);
                }
                for local_oid in 0..v.num_oids {
                    let (s, e) = v.seq_range(local_oid);
                    subj_offsets.push((vol_byte_base + s) as u32);
                    subj_lens.push((e - s) as u32);
                }
                vol_byte_base += raw.len().max(1);
            }

            let total_length = bdb.total_length;
            let chunk_bounds = build_balanced_chunks(&subj_lens, 64);
            Ok(Self {
                label: db_name.clone(),
                meta: TargetMeta::BlastDb(bdb),
                subj_concat,
                subj_offsets,
                subj_lens,
                total_length,
                num_seqs,
                chunk_bounds,
            })
        } else if let Some(ref subj_path) = cfg.subject {
            let recs = read_protein_fasta(subj_path)?;
            let num_seqs = recs.len();
            let total_res: usize = recs.iter().map(|r| r.seq.len()).sum();
            let total_bytes = total_res + num_seqs + 1;
            if total_bytes > u32::MAX as usize {
                return Err("Subject FASTA exceeds 4 GiB contiguous buffer limit".into());
            }
            let mut subj_concat = Vec::with_capacity(total_bytes);
            subj_concat.push(AA_SENTINEL);
            let mut subj_offsets = Vec::with_capacity(num_seqs);
            let mut subj_lens = Vec::with_capacity(num_seqs);
            let mut ids = Vec::with_capacity(num_seqs);
            let mut titles = Vec::with_capacity(num_seqs);
            for r in recs {
                subj_offsets.push(subj_concat.len() as u32);
                subj_lens.push(r.seq.len() as u32);
                subj_concat.extend_from_slice(&r.seq);
                subj_concat.push(AA_SENTINEL);
                ids.push(r.id);
                titles.push(r.title);
            }
            let chunk_bounds = build_balanced_chunks(&subj_lens, 64);
            Ok(Self {
                label: subj_path.display().to_string(),
                meta: TargetMeta::Fasta { ids, titles },
                subj_concat,
                subj_offsets,
                subj_lens,
                total_length: total_res as i64,
                num_seqs,
                chunk_bounds,
            })
        } else {
            Err("No target database or subject provided".into())
        }
    }

    #[inline]
    fn seq_slice(&self, oid: u32) -> &[u8] {
        let off = self.subj_offsets[oid as usize] as usize;
        let len = self.subj_lens[oid as usize] as usize;
        &self.subj_concat[off..off + len]
    }

    fn header_id_and_title(&self, oid: u32) -> (String, String) {
        match &self.meta {
            TargetMeta::BlastDb(bdb) => bdb.header_id_and_title(oid),
            TargetMeta::Fasta { ids, titles } => {
                (ids[oid as usize].clone(), titles[oid as usize].clone())
            }
        }
    }
}

fn decode_psq_parallel(raw: &[u8], dst: &mut [u8], num_threads: usize) {
    let n = raw.len();
    if num_threads <= 1 || n < 1_048_576 {
        simd::decode_ncbistdaa(raw, dst);
        return;
    }
    let threads = num_threads.min(32);
    let chunk_size = (n.div_ceil(threads) + 63) & !63;
    std::thread::scope(|s| {
        let mut src_rem = raw;
        let mut dst_rem = dst;
        while !src_rem.is_empty() {
            let take = chunk_size.min(src_rem.len());
            let (s_part, s_next) = src_rem.split_at(take);
            let (d_part, d_next) = dst_rem.split_at_mut(take);
            src_rem = s_next;
            dst_rem = d_next;
            s.spawn(move || {
                simd::decode_ncbistdaa(s_part, d_part);
            });
        }
    });
}

fn build_balanced_chunks(subj_lens: &[u32], target_chunks: usize) -> Vec<u32> {
    let n = subj_lens.len();
    if n == 0 {
        return vec![0];
    }
    let total: u64 = subj_lens.iter().map(|&l| l as u64 + 16).sum();
    let k = target_chunks.min(n).max(1);
    let per_chunk = total.div_ceil(k as u64);
    let mut bounds = Vec::with_capacity(k + 1);
    bounds.push(0u32);
    let mut acc = 0u64;
    for (i, &len) in subj_lens.iter().enumerate() {
        acc += len as u64 + 16;
        if acc >= per_chunk && bounds.len() < k {
            bounds.push((i + 1) as u32);
            acc = 0;
        }
    }
    if *bounds.last().unwrap() != n as u32 {
        bounds.push(n as u32);
    }
    bounds
}

struct QueryJob {
    id: String,
    title: String,
    seq: Vec<u8>,
    domain_hits: Vec<RpsDomainHit>,
    init_pssm: Pssm,
}

struct SubjectHit {
    subj_oid: u32,
    best_evalue: f64,
    hsps: Vec<(FinalHsp, AlignmentResult)>,
}

struct QueryRoundRecord {
    iter: usize,
    hsps: Vec<FinalHsp>,
    converged: bool,
}

struct QueryState {
    masked_round1: Option<Vec<u8>>,
    cur_pssm: Pssm,
    prev_included: HashSet<u32>,
    active: bool,
    records: Vec<QueryRoundRecord>,
}

/// Entry point for running a two-stage DELTA-BLAST search according to `Config`.
pub fn run(cfg: &Config) -> Result<(), String> {
    simd::set_simd_mode(cfg.simd_mode);

    if cfg.show_info {
        let cuda_info = if cfg.device == DevicePref::Cpu {
            "disabled (pure-cpu default, 0 MiB VRAM)".to_string()
        } else {
            match CudaBackend::try_load(cfg.gpu_id) {
                Ok(c) => format!(
                    "{} (sm_{}{}, {:.1} GiB, {})",
                    c.device_name,
                    c.cc_major,
                    c.cc_minor,
                    c.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    c.lib_path
                ),
                Err(e) => format!("unavailable ({e})"),
            }
        };
        println!(
            "deltablast-fast {} | cpu_simd={} | cuda={}",
            crate::cli::VERSION_STR,
            simd::active_isa_name(),
            cuda_info
        );
        return Ok(());
    }

    let prof_timing = std::env::var_os("DELTABLAST_FAST_PROFILE").is_some();
    let t_total = std::time::Instant::now();

    let matrix = load_matrix(&cfg.matrix, cfg.gap_open, cfg.gap_extend)?;
    let rps_db = RpsDb::load(&cfg.rpsdb)?;
    let raw_queries = read_protein_fasta(&cfg.query)?;
    let target_db = TargetDb::open(cfg)?;

    let mut query_recs = Vec::with_capacity(raw_queries.len());
    for mut r in raw_queries {
        if let Some((loc_s, loc_e)) = cfg.query_loc {
            let s0 = (loc_s - 1).min(r.seq.len());
            let e0 = loc_e.min(r.seq.len());
            if s0 < e0 {
                r.seq = r.seq[s0..e0].to_vec();
            } else {
                r.seq.clear();
            }
        }
        query_recs.push(r);
    }

    // ==================== Stage 1: Conserved Domain RPS-BLAST Lookup ====================
    let t_s1 = std::time::Instant::now();
    let rps_lookup = RpsLookupIndex::build(&rps_db, 9.82, cfg.num_threads);
    let q_slices: Vec<&[u8]> = query_recs.iter().map(|r| r.seq.as_slice()).collect();
    let domain_hits_all = search_domains_batch(
        &q_slices,
        &rps_db,
        &rps_lookup,
        cfg.domain_inclusion_ethresh,
        cfg.num_threads,
        cfg.show_domain_hits,
    );

    // ==================== Stage 1.5: Domain-Guided PSSM Construction ====================
    let n_q = query_recs.len();
    let pssm_slots: Vec<std::sync::Mutex<Option<Pssm>>> =
        (0..n_q).map(|_| std::sync::Mutex::new(None)).collect();
    let next_p = AtomicUsize::new(0);
    let p_workers = cfg.num_threads.min(n_q.max(1));
    std::thread::scope(|scope| {
        for _ in 0..p_workers {
            let recs_ref = &query_recs;
            let dh_ref = &domain_hits_all;
            let rps_ref = &rps_db;
            let mat_ref = &matrix;
            let slots_ref = &pssm_slots;
            let counter = &next_p;
            let pc = cfg.pseudocount;
            scope.spawn(move || loop {
                let qi = counter.fetch_add(1, Ordering::Relaxed);
                if qi >= recs_ref.len() {
                    break;
                }
                let pssm = Pssm::build_from_domains(
                    &recs_ref[qi].seq,
                    &dh_ref[qi],
                    rps_ref,
                    mat_ref,
                    pc,
                );
                *slots_ref[qi].lock().unwrap() = Some(pssm);
            });
        }
    });

    let mut jobs: Vec<QueryJob> = Vec::with_capacity(n_q);
    for ((r, dh), slot) in query_recs
        .into_iter()
        .zip(domain_hits_all.into_iter())
        .zip(pssm_slots.into_iter())
    {
        let init_pssm = slot.into_inner().unwrap().unwrap();
        jobs.push(QueryJob {
            id: r.id,
            title: r.title,
            seq: r.seq,
            domain_hits: dh,
            init_pssm,
        });
    }

    if prof_timing {
        let with_dom = jobs.iter().filter(|j| j.init_pssm.is_profile).count();
        eprintln!(
            "[deltablast-fast] Stage 1+1.5: {:.2}s ({with_dom}/{n_q} queries with CDD PSSM, rps_profs={})",
            t_s1.elapsed().as_secs_f64(),
            rps_db.profiles.len()
        );
    }

    // Optional GPU initialization: strictly skipped in default Pure-CPU mode (`DevicePref::Cpu`)!
    let mut cuda: Option<CudaBackend> = match cfg.device {
        DevicePref::Cpu => None,
        DevicePref::Gpu => {
            let mut b = CudaBackend::try_load(cfg.gpu_id)?;
            b.upload_db(
                &target_db.subj_concat,
                &target_db.subj_offsets,
                &target_db.subj_lens,
            )?;
            Some(b)
        }
        DevicePref::Auto => match CudaBackend::try_load(cfg.gpu_id) {
            Ok(mut b) => {
                if b.upload_db(
                    &target_db.subj_concat,
                    &target_db.subj_offsets,
                    &target_db.subj_lens,
                )
                .is_ok()
                {
                    Some(b)
                } else {
                    None
                }
            }
            Err(_) => None,
        },
    };

    let mut out_writer: Box<dyn Write> = match &cfg.out {
        Some(p) => Box::new(BufWriter::with_capacity(
            1 << 20,
            File::create(p).map_err(|e| format!("Cannot create '{}': {e}", p.display()))?,
        )),
        None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout())),
    };

    if cfg.outfmt.kind == OutFmtKind::Pairwise0 {
        write_pairwise_header(
            &mut out_writer,
            &rps_db,
            &target_db.label,
            target_db.num_seqs,
            target_db.total_length,
        )?;
    }

    let max_iters = if cfg.num_iterations == 0 {
        100
    } else {
        cfg.num_iterations
    };

    let mut last_global_pssm: Option<(String, String, Pssm)> = None;

    // ==================== Stage 2: PSSM-to-Protein DB Search ====================
    if cuda.is_none() && jobs.len() >= 2 {
        let mut states: Vec<QueryState> = jobs
            .iter()
            .map(|j| QueryState {
                masked_round1: cfg.seg.map(|sp| seg_mask(&j.seq, sp)),
                cur_pssm: j.init_pssm.clone(),
                prev_included: HashSet::new(),
                active: true,
                records: Vec::with_capacity(max_iters.min(8)),
            })
            .collect();

        for iter in 1..=max_iters {
            let active_indices: Vec<usize> = states
                .iter()
                .enumerate()
                .filter_map(|(i, st)| if st.active { Some(i) } else { None })
                .collect();
            if active_indices.is_empty() {
                break;
            }

            let t_s2a = std::time::Instant::now();
            let mut per_active_hits: Vec<Vec<RawHit>> = vec![Vec::new(); active_indices.len()];
            run_cpu_group_stage1(
                &states,
                &active_indices,
                iter,
                &target_db,
                &matrix,
                cfg,
                &mut per_active_hits,
            );
            let s2a_s = t_s2a.elapsed().as_secs_f64();
            let total_raw: usize = per_active_hits.iter().map(|v| v.len()).sum();
            let t_s2bc = std::time::Instant::now();

            let round_results: Vec<Vec<SubjectHit>> = finish_batch_stage2_and_stage3(
                &jobs,
                &states,
                &active_indices,
                per_active_hits,
                &target_db,
                &matrix,
                cfg,
            )?;

            if prof_timing {
                eprintln!(
                    "[deltablast-fast] iter={iter} active={} raw_hits={total_raw} S2A_scan={s2a_s:.2}s S2BC_gap+tb={:.2}s",
                    active_indices.len(),
                    t_s2bc.elapsed().as_secs_f64()
                );
            }

            let act_len = active_indices.len();
            if cfg.num_threads <= 1 || act_len <= 1 {
                for (pos, subj_hits) in round_results.into_iter().enumerate() {
                    let qi = active_indices[pos];
                    let job = &jobs[qi];
                    let st = &mut states[qi];
                    process_iteration_state(
                        job,
                        st,
                        iter,
                        max_iters,
                        subj_hits,
                        &target_db,
                        &matrix,
                        cfg,
                    )?;
                }
            } else {
                let slots: Vec<std::sync::Mutex<Option<Vec<SubjectHit>>>> = round_results
                    .into_iter()
                    .map(|v| std::sync::Mutex::new(Some(v)))
                    .collect();
                let errs: Vec<std::sync::Mutex<Option<String>>> =
                    (0..act_len).map(|_| std::sync::Mutex::new(None)).collect();
                let next_pos = AtomicUsize::new(0);
                let workers = cfg.num_threads.min(act_len);
                let states_ptr = states.as_mut_ptr() as usize;
                let active_ref = active_indices.as_slice();
                let jobs_ref = jobs.as_slice();
                let db_ref = &target_db;
                let mat_ref = &matrix;

                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        let slots_ref = &slots;
                        let errs_ref = &errs;
                        let next_ref = &next_pos;
                        scope.spawn(move || loop {
                            let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                            if pos >= act_len {
                                break;
                            }
                            let subj_hits = slots_ref[pos].lock().unwrap().take().unwrap_or_default();
                            let qi = active_ref[pos];
                            // SAFETY: active_indices holds distinct query indices, and each pos is
                            // claimed by at most one worker via fetch_add.
                            let st = unsafe { &mut *(states_ptr as *mut QueryState).add(qi) };
                            if let Err(e) = process_iteration_state(
                                &jobs_ref[qi],
                                st,
                                iter,
                                max_iters,
                                subj_hits,
                                db_ref,
                                mat_ref,
                                cfg,
                            ) {
                                *errs_ref[pos].lock().unwrap() = Some(e);
                            }
                        });
                    }
                });

                for e_slot in errs {
                    if let Some(e) = e_slot.into_inner().unwrap() {
                        return Err(e);
                    }
                }
            }
        }

        for (qi, job) in jobs.iter().enumerate() {
            if cfg.show_domain_hits {
                write_domain_hits_section(
                    &mut out_writer,
                    &cfg.outfmt,
                    &job.title,
                    job.seq.len(),
                    &rps_db,
                    &job.domain_hits,
                    cfg.line_length,
                )?;
            }
            for rec in &states[qi].records {
                write_iteration_hits(
                    &mut out_writer,
                    rec.iter,
                    cfg.num_iterations,
                    &target_db.label,
                    &job.title,
                    job.seq.len(),
                    &cfg.outfmt,
                    &rec.hsps,
                    rec.converged,
                    cfg.line_length,
                    cfg.num_descriptions,
                    cfg.num_alignments,
                )?;
            }
        }
        if let (Some(last_j), Some(last_st)) = (jobs.last(), states.pop()) {
            last_global_pssm = Some((last_j.id.clone(), last_j.title.clone(), last_st.cur_pssm));
        }
    } else {
        // Sequential per-query loop (single query on CPU, or opt-in GPU mode)
        for job in &jobs {
            if cfg.show_domain_hits {
                write_domain_hits_section(
                    &mut out_writer,
                    &cfg.outfmt,
                    &job.title,
                    job.seq.len(),
                    &rps_db,
                    &job.domain_hits,
                    cfg.line_length,
                )?;
            }
            let mut st = QueryState {
                masked_round1: cfg.seg.map(|sp| seg_mask(&job.seq, sp)),
                cur_pssm: job.init_pssm.clone(),
                prev_included: HashSet::new(),
                active: true,
                records: Vec::new(),
            };

            for iter in 1..=max_iters {
                let mask_ref = if iter == 1 && !st.cur_pssm.is_profile {
                    st.masked_round1.as_deref()
                } else {
                    None
                };

                let subj_hits = run_single_round(
                    job,
                    &st.cur_pssm,
                    mask_ref,
                    &target_db,
                    &matrix,
                    cfg,
                    cuda.as_mut(),
                )?;

                process_iteration_state(
                    job,
                    &mut st,
                    iter,
                    max_iters,
                    subj_hits,
                    &target_db,
                    &matrix,
                    cfg,
                )?;

                let rec = st.records.last().unwrap();
                write_iteration_hits(
                    &mut out_writer,
                    rec.iter,
                    cfg.num_iterations,
                    &target_db.label,
                    &job.title,
                    job.seq.len(),
                    &cfg.outfmt,
                    &rec.hsps,
                    rec.converged,
                    cfg.line_length,
                    cfg.num_descriptions,
                    cfg.num_alignments,
                )?;

                if !st.active {
                    break;
                }
            }
            last_global_pssm = Some((job.id.clone(), job.title.clone(), st.cur_pssm));
        }
    }

    write_outfmt7_footer(&mut out_writer, &cfg.outfmt)?;
    out_writer.flush().map_err(|e| e.to_string())?;

    if let Some((ref qid, ref qtitle, ref pssm)) = last_global_pssm {
        if let Some(ref p) = cfg.out_ascii_pssm {
            pssm.write_ascii_pssm(p, &matrix)?;
        }
        if let Some(ref p) = cfg.out_pssm {
            pssm.write_asn1_pssm(p, qid, qtitle, &matrix)?;
        }
    }

    if prof_timing {
        eprintln!(
            "[deltablast-fast] Total wall: {:.2}s",
            t_total.elapsed().as_secs_f64()
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn process_iteration_state(
    job: &QueryJob,
    st: &mut QueryState,
    iter: usize,
    max_iters: usize,
    subj_hits: Vec<SubjectHit>,
    target_db: &TargetDb,
    matrix: &ScoreMatrix,
    cfg: &Config,
) -> Result<(), String> {
    let mut included_oids: Vec<u32> = Vec::new();
    let mut included_alns: Vec<(&[u8], &AlignmentResult)> = Vec::new();
    for sh in &subj_hits {
        if sh.best_evalue <= cfg.inclusion_ethresh {
            included_oids.push(sh.subj_oid);
            let s_seq = target_db.seq_slice(sh.subj_oid);
            for (fh, aln) in &sh.hsps {
                if fh.evalue <= cfg.inclusion_ethresh {
                    included_alns.push((s_seq, aln));
                }
            }
        }
    }

    let is_multi_iter = cfg.num_iterations == 0 || cfg.num_iterations > 1;
    let has_new = included_oids.iter().any(|oid| !st.prev_included.contains(oid));
    let converged = is_multi_iter
        && iter < max_iters
        && (included_oids.is_empty() || (iter >= 2 && !has_new));

    let flat_hsps: Vec<FinalHsp> = subj_hits
        .iter()
        .flat_map(|sh| sh.hsps.iter().map(|(fh, _)| fh.clone()))
        .collect();

    let need_next_pssm = (!converged && iter < max_iters)
        || (cfg.save_pssm_after_last_round && (converged || iter == max_iters))
        || cfg.save_each_pssm;

    if need_next_pssm && !included_alns.is_empty() {
        st.cur_pssm = Pssm::build_from_hits(&job.seq, &included_alns, matrix, cfg.pseudocount);
    }

    if cfg.save_each_pssm {
        if let Some(ref p) = cfg.out_ascii_pssm {
            let per_iter = PathBuf::from(format!("{}.{}", p.display(), iter));
            st.cur_pssm.write_ascii_pssm(&per_iter, matrix)?;
        }
        if let Some(ref p) = cfg.out_pssm {
            let per_iter = PathBuf::from(format!("{}.{}", p.display(), iter));
            st.cur_pssm
                .write_asn1_pssm(&per_iter, &job.id, &job.title, matrix)?;
        }
    }

    for oid in included_oids {
        st.prev_included.insert(oid);
    }

    st.records.push(QueryRoundRecord {
        iter,
        hsps: flat_hsps,
        converged,
    });
    if converged {
        st.active = false;
    }
    Ok(())
}

struct PackedGroup {
    members: Vec<usize>,
    pssm_addrs: Vec<usize>,
    q_lens: Vec<u32>,
    g_ucuts: Vec<i32>,
    diag_offsets: Vec<u32>,
    diag_masks: Vec<u32>,
    diag_total: u32,
    cell_8000: Vec<u32>,
    overflow_u16: Vec<u16>,
}

/// Pure-CPU L1D-resident direct-cell multi-query Stage 2A scan:
/// Packs up to 6 active queries (`q_len < 4096`) into ONE 32 KB `cell_8000` + `uint16_t`
/// overflow + L1D `uint16_t diag_pool`, sharing 1 subject DB pass + 3-mer encoding across
/// all members while staying 100% bit-exact with single-query CPU and GPU!
#[allow(clippy::too_many_arguments)]
fn run_cpu_group_stage1(
    states: &[QueryState],
    active_indices: &[usize],
    iter: usize,
    target_db: &TargetDb,
    matrix: &ScoreMatrix,
    cfg: &Config,
    out_per_active: &mut [Vec<RawHit>],
) {
    if target_db.num_seqs == 0 || active_indices.is_empty() {
        return;
    }
    let eff_db_len = cfg.dbsize.unwrap_or(target_db.total_length);
    let x_drop_ungap =
        (cfg.xdrop_ungap * std::f64::consts::LN_2 / matrix.ungapped.lambda).floor() as i32;
    let win = cfg.window_size.max(0) as usize;
    let n_chunks = target_db.chunk_bounds.len().saturating_sub(1);
    let n_active = active_indices.len();

    // Build per-query lookup tables in parallel when many queries
    let lookup_slots: Vec<std::sync::Mutex<Option<(PssmLookup, i32)>>> =
        (0..n_active).map(|_| std::sync::Mutex::new(None)).collect();
    let next_l = AtomicUsize::new(0);
    let l_workers = cfg.num_threads.min(n_active.max(1));
    std::thread::scope(|scope| {
        for _ in 0..l_workers {
            let slots_ref = &lookup_slots;
            let counter = &next_l;
            scope.spawn(move || loop {
                let pos = counter.fetch_add(1, Ordering::Relaxed);
                if pos >= n_active {
                    break;
                }
                let qi = active_indices[pos];
                let pssm = &states[qi].cur_pssm;
                let mask_ref = if iter == 1 && !pssm.is_profile {
                    states[qi].masked_round1.as_deref()
                } else {
                    None
                };
                let lk = PssmLookup::build(pssm, mask_ref, cfg.threshold);
                let uc = matrix.ungapped_cutoff(pssm.q_len, eff_db_len, cfg.evalue, cfg.gap_trigger);
                *slots_ref[pos].lock().unwrap() = Some((lk, uc));
            });
        }
    });

    let mut lookups = Vec::with_capacity(n_active);
    let mut u_cuts = Vec::with_capacity(n_active);
    for slot in lookup_slots {
        let (lk, uc) = slot.into_inner().unwrap().unwrap();
        lookups.push(lk);
        u_cuts.push(uc);
    }

    // Partition into L1D-friendly packed groups (<= 8 members, diag_pool <= 8192 u16 = 16 KB)
    let mut raw_groups: Vec<Vec<usize>> = Vec::new();
    let mut solo: Vec<usize> = Vec::new();
    let mut cur_grp: Vec<usize> = Vec::new();
    let mut cur_diag = 0usize;
    let mut cur_ent = 0usize;

    for (pos, &qi) in active_indices.iter().enumerate() {
        let q_len = states[qi].cur_pssm.q_len;
        let ent = lookups[pos].entries.len();
        if q_len < 3 || ent == 0 {
            continue;
        }
        if q_len >= 4096 || ent > 55000 {
            solo.push(pos);
            continue;
        }
        let dsz = (q_len + win + 64).max(128).next_power_of_two();
        if !cur_grp.is_empty()
            && (cur_grp.len() >= 8 || cur_diag + dsz > 8192 || cur_ent + ent > 60000)
        {
            raw_groups.push(std::mem::take(&mut cur_grp));
            cur_diag = 0;
            cur_ent = 0;
        }
        cur_grp.push(pos);
        cur_diag += dsz;
        cur_ent += ent;
    }
    if !cur_grp.is_empty() {
        raw_groups.push(cur_grp);
    }

    let mut packed_groups: Vec<PackedGroup> = Vec::with_capacity(raw_groups.len());
    for grp in raw_groups {
        if grp.len() == 1 && lookups[grp[0]].can_use_fast_cell {
            solo.push(grp[0]);
            continue;
        }
        let m_cnt = grp.len();
        let mut pssm_addrs = Vec::with_capacity(m_cnt);
        let mut q_lens = Vec::with_capacity(m_cnt);
        let mut g_ucuts = Vec::with_capacity(m_cnt);
        let mut diag_offsets = Vec::with_capacity(m_cnt);
        let mut diag_masks = Vec::with_capacity(m_cnt);
        let mut diag_acc = 0u32;

        for &pos in &grp {
            let qi = active_indices[pos];
            let pssm = &states[qi].cur_pssm;
            pssm_addrs.push(pssm.scores.as_ptr() as usize);
            q_lens.push(pssm.q_len as u32);
            g_ucuts.push(u_cuts[pos]);
            let dsz = ((pssm.q_len + win + 64).max(128).next_power_of_two()) as u32;
            diag_offsets.push(diag_acc);
            diag_masks.push(dsz - 1);
            diag_acc += dsz;
        }

        let grp_ent: usize = grp.iter().map(|&pos| lookups[pos].entries.len()).sum();
        let mut cell_8000 = vec![0u32; NUM_KMER_BUCKETS];
        let mut overflow_u16: Vec<u16> = Vec::with_capacity(grp_ent.max(1024));
        let mut bucket_tmp: Vec<u16> = Vec::with_capacity(32);
        let mut overflow_ok = true;

        for (c, cell_slot) in cell_8000.iter_mut().enumerate() {
            bucket_tmp.clear();
            for (m, &pos) in grp.iter().enumerate() {
                let lk = &lookups[pos];
                let beg = lk.offsets[c] as usize;
                let end = lk.offsets[c + 1] as usize;
                if beg < end {
                    let m_shift = (m as u16) << 12;
                    for &qp in &lk.entries[beg..end] {
                        bucket_tmp.push(m_shift | (qp as u16));
                    }
                }
            }
            match bucket_tmp.len() {
                0 => {}
                1 => {
                    *cell_slot = (bucket_tmp[0] as u32) + 1;
                }
                2 => {
                    *cell_slot = 0x8000_0000u32
                        | ((bucket_tmp[1] as u32) << 15)
                        | (bucket_tmp[0] as u32);
                }
                cnt => {
                    let ov_beg = overflow_u16.len();
                    if ov_beg > 65535 || cnt > 16383 {
                        overflow_ok = false;
                        break;
                    }
                    *cell_slot =
                        0xC000_0000u32 | ((cnt as u32) << 16) | (ov_beg as u32);
                    overflow_u16.extend_from_slice(&bucket_tmp);
                }
            }
        }

        if !overflow_ok {
            for pos in grp {
                solo.push(pos);
            }
            continue;
        }

        packed_groups.push(PackedGroup {
            members: grp,
            pssm_addrs,
            q_lens,
            g_ucuts,
            diag_offsets,
            diag_masks,
            diag_total: diag_acc,
            cell_8000,
            overflow_u16,
        });
    }

    // Execute ALL packed groups using flat `(group_idx, chunk_idx)` work stealing so there is
    // ONLY ONE thread-pool scope across all groups -> zero inter-group barrier overhead!
    if !packed_groups.is_empty() {
        let n_grps = packed_groups.len();
        let total_tasks = n_grps * n_chunks.max(1);
        if cfg.num_threads <= 1 || total_tasks <= 1 {
            let mut diag_pool = Vec::new();
            let mut ghits = Vec::new();
            for pg in &packed_groups {
                let ptrs: Vec<*const i8> =
                    pg.pssm_addrs.iter().map(|&a| a as *const i8).collect();
                diag_pool.resize(pg.diag_total as usize, 0u16);
                simd::fast_scan_pssm_group_chunk(
                    &target_db.subj_concat,
                    &target_db.subj_offsets,
                    &target_db.subj_lens,
                    0,
                    target_db.num_seqs as u32,
                    &ptrs,
                    &pg.q_lens,
                    &pg.g_ucuts,
                    &pg.diag_offsets,
                    &pg.diag_masks,
                    &pg.cell_8000,
                    &pg.overflow_u16,
                    cfg.window_size,
                    x_drop_ungap,
                    &mut diag_pool,
                    &mut ghits,
                );
                for gh in &ghits {
                    let pos = pg.members[gh.q_idx as usize];
                    out_per_active[pos].push(RawHit {
                        subj_oid: gh.subj_oid,
                        q_start: gh.q_start,
                        q_end: gh.q_end,
                        s_start: gh.s_start,
                        s_end: gh.s_end,
                        seed_q: gh.seed_q,
                        seed_s: gh.seed_s,
                        score: gh.score,
                    });
                }
            }
        } else {
            let workers = cfg.num_threads.min(total_tasks);
            let next_task = AtomicUsize::new(0);
            let mut per_worker: Vec<Vec<(usize, RawHit)>> =
                (0..workers).map(|_| Vec::new()).collect();
            let groups_ref = &packed_groups;
            let bounds = &target_db.chunk_bounds;
            let win_i32 = cfg.window_size;

            std::thread::scope(|scope| {
                for slot in &mut per_worker {
                    let next_ref = &next_task;
                    scope.spawn(move || {
                        let mut diag_pool: Vec<u16> = Vec::new();
                        let mut local_buf: Vec<GroupHit> = Vec::new();
                        let mut ptrs: Vec<*const i8> = Vec::with_capacity(8);
                        loop {
                            let t = next_ref.fetch_add(1, Ordering::Relaxed);
                            if t >= total_tasks {
                                break;
                            }
                            let gi = t / n_chunks;
                            let ci = t % n_chunks;
                            let pg = &groups_ref[gi];
                            ptrs.clear();
                            for &a in &pg.pssm_addrs {
                                ptrs.push(a as *const i8);
                            }
                            if diag_pool.len() < pg.diag_total as usize {
                                diag_pool.resize(pg.diag_total as usize, 0u16);
                            }
                            simd::fast_scan_pssm_group_chunk(
                                &target_db.subj_concat,
                                &target_db.subj_offsets,
                                &target_db.subj_lens,
                                bounds[ci],
                                bounds[ci + 1],
                                &ptrs,
                                &pg.q_lens,
                                &pg.g_ucuts,
                                &pg.diag_offsets,
                                &pg.diag_masks,
                                &pg.cell_8000,
                                &pg.overflow_u16,
                                win_i32,
                                x_drop_ungap,
                                &mut diag_pool[..pg.diag_total as usize],
                                &mut local_buf,
                            );
                            for gh in &local_buf {
                                let pos = pg.members[gh.q_idx as usize];
                                slot.push((
                                    pos,
                                    RawHit {
                                        subj_oid: gh.subj_oid,
                                        q_start: gh.q_start,
                                        q_end: gh.q_end,
                                        s_start: gh.s_start,
                                        s_end: gh.s_end,
                                        seed_q: gh.seed_q,
                                        seed_s: gh.seed_s,
                                        score: gh.score,
                                    },
                                ));
                            }
                        }
                    });
                }
            });

            for wv in per_worker {
                for (pos, rh) in wv {
                    out_per_active[pos].push(rh);
                }
            }
        }
    }

    // Remaining solo queries (singletons or q_len >= 4096)
    for pos in solo {
        let qi = active_indices[pos];
        let pssm = &states[qi].cur_pssm;
        let lk = &lookups[pos];
        let u_cut = u_cuts[pos];
        let dsz = (pssm.q_len + win + 64).max(128).next_power_of_two();
        if cfg.num_threads <= 1 || n_chunks <= 1 {
            let mut diag16 = vec![0u16; dsz];
            let mut diag32 = vec![0i32; dsz];
            let mut buf = Vec::new();
            if lk.can_use_fast_cell {
                simd::fast_scan_pssm_chunk(
                    &target_db.subj_concat,
                    &target_db.subj_offsets,
                    &target_db.subj_lens,
                    0,
                    target_db.num_seqs as u32,
                    &pssm.scores,
                    pssm.q_len as u32,
                    &lk.cell_8000,
                    &lk.overflow_u16,
                    cfg.window_size,
                    x_drop_ungap,
                    u_cut,
                    &mut diag16,
                    &mut buf,
                );
            } else {
                simd::scan_pssm_chunk(
                    &target_db.subj_concat,
                    &target_db.subj_offsets,
                    &target_db.subj_lens,
                    0,
                    target_db.num_seqs as u32,
                    &pssm.scores,
                    pssm.q_len as u32,
                    &lk.pv,
                    &lk.offsets,
                    &lk.entries,
                    cfg.window_size,
                    x_drop_ungap,
                    u_cut,
                    &mut diag32,
                    &mut buf,
                );
            }
            out_per_active[pos].extend_from_slice(&buf);
        } else {
            let workers = cfg.num_threads.min(n_chunks);
            let next_chunk = AtomicUsize::new(0);
            let mut per_worker: Vec<Vec<RawHit>> = (0..workers).map(|_| Vec::new()).collect();
            let bounds = &target_db.chunk_bounds;
            std::thread::scope(|scope| {
                for slot in &mut per_worker {
                    let next_ref = &next_chunk;
                    scope.spawn(move || {
                        let mut diag16 = vec![0u16; dsz];
                        let mut diag32 = vec![0i32; dsz];
                        let mut buf = Vec::new();
                        loop {
                            let c = next_ref.fetch_add(1, Ordering::Relaxed);
                            if c >= n_chunks {
                                break;
                            }
                            if lk.can_use_fast_cell {
                                simd::fast_scan_pssm_chunk(
                                    &target_db.subj_concat,
                                    &target_db.subj_offsets,
                                    &target_db.subj_lens,
                                    bounds[c],
                                    bounds[c + 1],
                                    &pssm.scores,
                                    pssm.q_len as u32,
                                    &lk.cell_8000,
                                    &lk.overflow_u16,
                                    cfg.window_size,
                                    x_drop_ungap,
                                    u_cut,
                                    &mut diag16,
                                    &mut buf,
                                );
                            } else {
                                simd::scan_pssm_chunk(
                                    &target_db.subj_concat,
                                    &target_db.subj_offsets,
                                    &target_db.subj_lens,
                                    bounds[c],
                                    bounds[c + 1],
                                    &pssm.scores,
                                    pssm.q_len as u32,
                                    &lk.pv,
                                    &lk.offsets,
                                    &lk.entries,
                                    cfg.window_size,
                                    x_drop_ungap,
                                    u_cut,
                                    &mut diag32,
                                    &mut buf,
                                );
                            }
                            slot.extend_from_slice(&buf);
                        }
                    });
                }
            });
            for wv in per_worker {
                out_per_active[pos].extend_from_slice(&wv);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_round(
    job: &QueryJob,
    pssm: &Pssm,
    masked_query: Option<&[u8]>,
    target_db: &TargetDb,
    matrix: &ScoreMatrix,
    cfg: &Config,
    mut cuda: Option<&mut CudaBackend>,
) -> Result<Vec<SubjectHit>, String> {
    if target_db.num_seqs == 0 || pssm.q_len < 3 {
        return Ok(Vec::new());
    }

    let eff_db_len = cfg.dbsize.unwrap_or(target_db.total_length);
    let x_drop_ungap =
        (cfg.xdrop_ungap * std::f64::consts::LN_2 / matrix.ungapped.lambda).floor() as i32;
    let ungapped_cutoff =
        matrix.ungapped_cutoff(pssm.q_len, eff_db_len, cfg.evalue, cfg.gap_trigger);

    let lookup = PssmLookup::build(pssm, masked_query, cfg.threshold);
    if lookup.entries.is_empty() {
        return Ok(Vec::new());
    }

    let mut raw_hits: Vec<RawHit> = Vec::new();
    if let Some(ref mut gpu) = cuda {
        gpu.upload_pssm(
            &pssm.scores,
            &lookup.q_valid,
            pssm.q_len as u32,
            &lookup.pv,
            &lookup.offsets,
            &lookup.entries,
        )?;
        gpu.scan_pssm(
            cfg.threshold,
            cfg.window_size,
            x_drop_ungap,
            ungapped_cutoff,
            &mut raw_hits,
        )?;
    } else {
        let win = cfg.window_size.max(0) as usize;
        let dsz = (pssm.q_len + win + 64).max(128).next_power_of_two();
        let n_chunks = target_db.chunk_bounds.len().saturating_sub(1);
        if cfg.num_threads <= 1 || n_chunks <= 1 {
            if lookup.can_use_fast_cell {
                let mut diag16 = vec![0u16; dsz];
                simd::fast_scan_pssm_chunk(
                    &target_db.subj_concat,
                    &target_db.subj_offsets,
                    &target_db.subj_lens,
                    0,
                    target_db.num_seqs as u32,
                    &pssm.scores,
                    pssm.q_len as u32,
                    &lookup.cell_8000,
                    &lookup.overflow_u16,
                    cfg.window_size,
                    x_drop_ungap,
                    ungapped_cutoff,
                    &mut diag16,
                    &mut raw_hits,
                );
            } else {
                let mut diag_last = vec![0i32; dsz];
                simd::scan_pssm_chunk(
                    &target_db.subj_concat,
                    &target_db.subj_offsets,
                    &target_db.subj_lens,
                    0,
                    target_db.num_seqs as u32,
                    &pssm.scores,
                    pssm.q_len as u32,
                    &lookup.pv,
                    &lookup.offsets,
                    &lookup.entries,
                    cfg.window_size,
                    x_drop_ungap,
                    ungapped_cutoff,
                    &mut diag_last,
                    &mut raw_hits,
                );
            }
        } else {
            let workers = cfg.num_threads.min(n_chunks);
            let next_chunk = AtomicUsize::new(0);
            let mut per_worker: Vec<Vec<RawHit>> = (0..workers).map(|_| Vec::new()).collect();
            let bounds = &target_db.chunk_bounds;
            let lookup_ref = &lookup;
            std::thread::scope(|scope| {
                for slot in &mut per_worker {
                    let next_ref = &next_chunk;
                    scope.spawn(move || {
                        let mut local_buf = Vec::new();
                        let mut diag16 = vec![0u16; dsz];
                        let mut diag_last = vec![0i32; dsz];
                        loop {
                            let c = next_ref.fetch_add(1, Ordering::Relaxed);
                            if c >= n_chunks {
                                break;
                            }
                            if lookup_ref.can_use_fast_cell {
                                simd::fast_scan_pssm_chunk(
                                    &target_db.subj_concat,
                                    &target_db.subj_offsets,
                                    &target_db.subj_lens,
                                    bounds[c],
                                    bounds[c + 1],
                                    &pssm.scores,
                                    pssm.q_len as u32,
                                    &lookup_ref.cell_8000,
                                    &lookup_ref.overflow_u16,
                                    cfg.window_size,
                                    x_drop_ungap,
                                    ungapped_cutoff,
                                    &mut diag16,
                                    &mut local_buf,
                                );
                            } else {
                                simd::scan_pssm_chunk(
                                    &target_db.subj_concat,
                                    &target_db.subj_offsets,
                                    &target_db.subj_lens,
                                    bounds[c],
                                    bounds[c + 1],
                                    &pssm.scores,
                                    pssm.q_len as u32,
                                    &lookup_ref.pv,
                                    &lookup_ref.offsets,
                                    &lookup_ref.entries,
                                    cfg.window_size,
                                    x_drop_ungap,
                                    ungapped_cutoff,
                                    &mut diag_last,
                                    &mut local_buf,
                                );
                            }
                            slot.extend_from_slice(&local_buf);
                        }
                    });
                }
            });
            for v in per_worker {
                raw_hits.extend_from_slice(&v);
            }
        }
    }

    finish_stage2_and_stage3(
        job,
        pssm,
        raw_hits,
        target_db,
        matrix,
        cfg,
        cfg.num_threads,
        cuda,
    )
}

/// Flattened work-stealing Stage 2B (gapped X-drop) + Stage 2C (traceback + CBS) across ALL
/// active queries simultaneously so giant/repetitive straggler queries (e.g. 6,885-aa NRPS)
/// saturate all CPU cores with zero straggler tail while staying 100% bit-exact with single-query/GPU!
#[allow(clippy::too_many_arguments)]
fn finish_batch_stage2_and_stage3(
    jobs: &[QueryJob],
    states: &[QueryState],
    active_indices: &[usize],
    per_active_hits: Vec<Vec<RawHit>>,
    target_db: &TargetDb,
    matrix: &ScoreMatrix,
    cfg: &Config,
) -> Result<Vec<Vec<SubjectHit>>, String> {
    let n_act = active_indices.len();
    if n_act == 0 {
        return Ok(Vec::new());
    }

    let eff_db_len = cfg.dbsize.unwrap_or(target_db.total_length);
    let x_drop_gap =
        (cfg.xdrop_gap * std::f64::consts::LN_2 / matrix.gapped.lambda).floor() as i32;
    let x_drop_gap_final =
        (cfg.xdrop_gap_final * std::f64::consts::LN_2 / matrix.gapped.lambda).floor() as i32;

    // 1. Deduplicate raw hits -> per-query GapTask lists & search spaces
    let mut search_spaces = vec![1.0f64; n_act];
    let mut gapped_cutoffs = vec![18i32; n_act];
    let mut flat_tasks: Vec<(u32, GapTask)> = Vec::new();
    let mut task_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_act);

    for (pos, mut raw_hits) in per_active_hits.into_iter().enumerate() {
        let qi = active_indices[pos];
        let pssm = &states[qi].cur_pssm;
        let sp = if let Some(s) = cfg.searchsp {
            s as f64
        } else {
            let (_, _, s) =
                matrix.effective_search_space(pssm.q_len as i64, eff_db_len, target_db.num_seqs as i64);
            s
        };
        search_spaces[pos] = sp;
        let gcut = matrix.gapped_cutoff(sp, cfg.evalue);
        gapped_cutoffs[pos] = gcut;

        let t_beg = flat_tasks.len();
        if !raw_hits.is_empty() {
            raw_hits.sort_unstable_by(|a, b| {
                a.subj_oid
                    .cmp(&b.subj_oid)
                    .then(b.score.cmp(&a.score))
                    .then(a.q_start.cmp(&b.q_start))
                    .then(a.s_start.cmp(&b.s_start))
                    .then(a.q_end.cmp(&b.q_end))
                    .then(a.s_end.cmp(&b.s_end))
            });
            let mut i = 0usize;
            while i < raw_hits.len() {
                let oid = raw_hits[i].subj_oid;
                let mut j = i + 1;
                while j < raw_hits.len() && raw_hits[j].subj_oid == oid {
                    j += 1;
                }
                let s_off = target_db.subj_offsets[oid as usize];
                let s_len = target_db.subj_lens[oid as usize];
                let mut kept: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(6);
                for h in &raw_hits[i..j] {
                    let overlaps = kept.iter().any(|&(qs, qe, ss, se)| {
                        h.seed_q >= qs && h.seed_q < qe && h.seed_s >= ss && h.seed_s < se
                    });
                    if !overlaps {
                        kept.push((h.q_start, h.q_end, h.s_start, h.s_end));
                        flat_tasks.push((
                            pos as u32,
                            GapTask {
                                subj_oid: oid,
                                s_off,
                                s_len,
                                seed_q: h.seed_q,
                                seed_s: h.seed_s,
                                cutoff: gcut,
                                _pad0: 0,
                                _pad1: 0,
                            },
                        ));
                        if kept.len() >= 6 {
                            break;
                        }
                    }
                }
                i = j;
            }
        }
        task_ranges.push((t_beg, flat_tasks.len()));
    }

    if flat_tasks.is_empty() {
        return Ok((0..n_act).map(|_| Vec::new()).collect());
    }

    // 2. Flattened Stage 2B gapped X-drop across ALL CPU threads (zero straggler tail!)
    let total_t = flat_tasks.len();
    let mut flat_scores = vec![0i32; total_t];
    if cfg.num_threads <= 1 || total_t < 64 {
        let mut sh = Vec::new();
        let mut se = Vec::new();
        for (idx, &(pos_u, t)) in flat_tasks.iter().enumerate() {
            let pssm = &states[active_indices[pos_u as usize]].cur_pssm;
            let s_seq = target_db.seq_slice(t.subj_oid);
            flat_scores[idx] = simd::pssm_gapped_score(
                &pssm.scores,
                pssm.q_len,
                t.seed_q as usize,
                s_seq,
                t.seed_s as usize,
                matrix.gap_open,
                matrix.gap_extend,
                x_drop_gap,
                &mut sh,
                &mut se,
            );
        }
    } else {
        const BLOCK: usize = 64;
        let n_blocks = total_t.div_ceil(BLOCK);
        let workers = cfg.num_threads.min(n_blocks);
        let next_blk = AtomicUsize::new(0);
        let tasks_ref = &flat_tasks;
        let scores_addr = flat_scores.as_mut_ptr() as usize;
        let go = matrix.gap_open;
        let ge = matrix.gap_extend;
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let next_ref = &next_blk;
                scope.spawn(move || {
                    let mut sh = Vec::new();
                    let mut se = Vec::new();
                    let scores_ptr = scores_addr as *mut i32;
                    loop {
                        let b = next_ref.fetch_add(1, Ordering::Relaxed);
                        if b >= n_blocks {
                            break;
                        }
                        let beg = b * BLOCK;
                        let end = (beg + BLOCK).min(total_t);
                        for (idx, &(pos_u, t)) in tasks_ref.iter().enumerate().take(end).skip(beg) {
                            let pssm = &states[active_indices[pos_u as usize]].cur_pssm;
                            let s_seq = target_db.seq_slice(t.subj_oid);
                            let sc = simd::pssm_gapped_score(
                                &pssm.scores,
                                pssm.q_len,
                                t.seed_q as usize,
                                s_seq,
                                t.seed_s as usize,
                                go,
                                ge,
                                x_drop_gap,
                                &mut sh,
                                &mut se,
                            );
                            unsafe { *scores_ptr.add(idx) = sc };
                        }
                    }
                });
            }
        });
    }

    // 3. Collect per-query surviving candidate subjects & flatten Stage 2C tracebacks
    type SeedList = Vec<(i32, u32, u32)>;
    type CandEntry = (usize, u32, SeedList);
    type SubjCand = (u32, i32, SeedList);
    let max_cands = (cfg.max_target_seqs + 80).max(560);
    let mut cbs_caches: Vec<Option<PssmCompCache>> = (0..n_act).map(|_| None).collect();
    let mut flat_cands: Vec<CandEntry> = Vec::new();

    for pos in 0..n_act {
        let (t_beg, t_end) = task_ranges[pos];
        if t_beg == t_end {
            continue;
        }
        let gcut = gapped_cutoffs[pos];
        let mut cands: Vec<SubjCand> = Vec::new();
        let mut k = t_beg;
        while k < t_end {
            let oid = flat_tasks[k].1.subj_oid;
            let mut best_sc = i32::MIN;
            let mut seeds: Vec<(i32, u32, u32)> = Vec::new();
            while k < t_end && flat_tasks[k].1.subj_oid == oid {
                let sc = flat_scores[k];
                if sc >= gcut {
                    if sc > best_sc {
                        best_sc = sc;
                    }
                    seeds.push((sc, flat_tasks[k].1.seed_q, flat_tasks[k].1.seed_s));
                }
                k += 1;
            }
            if !seeds.is_empty() {
                seeds.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                cands.push((oid, best_sc, seeds));
            }
        }
        if !cands.is_empty() {
            cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            if cands.len() > max_cands {
                cands.truncate(max_cands);
            }
            let qi = active_indices[pos];
            cbs_caches[pos] = Some(PssmCompCache::build(&states[qi].cur_pssm, matrix));
            for (oid, _, seeds) in cands {
                flat_cands.push((pos, oid, seeds));
            }
        }
    }

    if flat_cands.is_empty() {
        return Ok((0..n_act).map(|_| Vec::new()).collect());
    }

    // LPT ordering: launch heaviest traceback candidates first to prevent worker tail stragglers.
    if cfg.num_threads > 1 && flat_cands.len() >= 16 {
        flat_cands.sort_unstable_by(|a, b| {
            let wa = states[active_indices[a.0]].cur_pssm.q_len * a.2.len();
            let wb = states[active_indices[b.0]].cur_pssm.q_len * b.2.len();
            wb.cmp(&wa).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1))
        });
    }

    struct RawSubjTrace {
        pos: usize,
        subj_oid: u32,
        best_evalue: f64,
        best_bitscore: f64,
        qcovs: usize,
        hsps: Vec<(f64, f64, AlignmentResult)>,
    }

    let trace_one = |pos: usize,
                     oid: u32,
                     seeds: &[(i32, u32, u32)],
                     sc: &mut AlignScratch|
     -> Option<RawSubjTrace> {
        let qi = active_indices[pos];
        let pssm = &states[qi].cur_pssm;
        let cbs_cache = cbs_caches[pos].as_ref().unwrap();
        let gcut = gapped_cutoffs[pos];
        let search_space = search_spaces[pos];
        let s_seq = target_db.seq_slice(oid);
        let mut raw_hsps: Vec<(f64, f64, AlignmentResult)> = Vec::new();
        let max_hsps = cfg.max_hsps.unwrap_or(6);

        for (s_idx, &(s_sc, seed_q, seed_s)) in seeds.iter().enumerate() {
            if s_idx > 0 && s_sc < gcut + 8 {
                break;
            }
            let sq = seed_q as usize;
            let ss = seed_s as usize;
            let already_covered = raw_hsps.iter().any(|(_, _, a)| {
                sq >= a.q_start && sq < a.q_end && ss >= a.s_start && ss < a.s_end
            });
            if already_covered {
                continue;
            }
            let aln = align_pssm_traceback_with_scratch(
                pssm,
                s_seq,
                sq,
                ss,
                matrix.gap_open,
                matrix.gap_extend,
                x_drop_gap_final,
                sc,
            );
            if aln.align_len == 0 {
                continue;
            }
            let dup = raw_hsps.iter().any(|(_, _, prev)| {
                let q_ov = aln
                    .q_end
                    .min(prev.q_end)
                    .saturating_sub(aln.q_start.max(prev.q_start));
                let s_ov = aln
                    .s_end
                    .min(prev.s_end)
                    .saturating_sub(aln.s_start.max(prev.s_start));
                let q_min = (aln.q_end - aln.q_start)
                    .min(prev.q_end - prev.q_start)
                    .max(1);
                let s_min = (aln.s_end - aln.s_start)
                    .min(prev.s_end - prev.s_start)
                    .max(1);
                q_ov * 2 >= q_min && s_ov * 2 >= s_min
            });
            if dup {
                continue;
            }
            let qcovhsp_f =
                100.0 * ((aln.q_end - aln.q_start) as f64) / (pssm.q_len.max(1) as f64);
            if qcovhsp_f < cfg.qcov_hsp_perc {
                continue;
            }
            let (bitscore, evalue) =
                cbs_cache.score(aln.raw_score, s_seq, matrix, search_space, cfg.comp_based_stats);
            if evalue <= cfg.evalue {
                raw_hsps.push((evalue, bitscore, aln));
            }
        }

        if raw_hsps.is_empty() {
            return None;
        }
        raw_hsps.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then(b.1.total_cmp(&a.1))
                .then(a.2.q_start.cmp(&b.2.q_start))
                .then(a.2.s_start.cmp(&b.2.s_start))
        });
        if raw_hsps.len() > max_hsps {
            raw_hsps.truncate(max_hsps);
        }
        let mut intervals: Vec<(usize, usize)> =
            raw_hsps.iter().map(|(_, _, a)| (a.q_start, a.q_end)).collect();
        intervals.sort_unstable();
        let mut covered = 0usize;
        let mut cur_s = 0usize;
        let mut cur_e = 0usize;
        for (s, e) in intervals {
            if s > cur_e {
                covered += cur_e - cur_s;
                cur_s = s;
                cur_e = e;
            } else if e > cur_e {
                cur_e = e;
            }
        }
        covered += cur_e - cur_s;
        let qcovs = ((covered as f64 * 100.0) / (pssm.q_len.max(1) as f64)).round() as usize;
        Some(RawSubjTrace {
            pos,
            subj_oid: oid,
            best_evalue: raw_hsps[0].0,
            best_bitscore: raw_hsps[0].1,
            qcovs,
            hsps: raw_hsps,
        })
    };

    let traced_all: Vec<RawSubjTrace> = if cfg.num_threads <= 1 || flat_cands.len() < 16 {
        let mut sc = AlignScratch::default();
        flat_cands
            .iter()
            .filter_map(|(pos, oid, seeds)| trace_one(*pos, *oid, seeds, &mut sc))
            .collect()
    } else {
        const CBLK: usize = 4;
        let n_cblks = flat_cands.len().div_ceil(CBLK);
        let workers = cfg.num_threads.min(n_cblks);
        let next_c = AtomicUsize::new(0);
        let mut per_worker: Vec<Vec<RawSubjTrace>> = (0..workers).map(|_| Vec::new()).collect();
        let cands_ref = &flat_cands;
        let trace_ref = &trace_one;
        std::thread::scope(|scope| {
            for slot in &mut per_worker {
                let next_ref = &next_c;
                scope.spawn(move || {
                    let mut sc = AlignScratch::default();
                    loop {
                        let b = next_ref.fetch_add(1, Ordering::Relaxed);
                        if b >= n_cblks {
                            break;
                        }
                        let beg = b * CBLK;
                        let end = (beg + CBLK).min(cands_ref.len());
                        for (pos, oid, seeds) in cands_ref.iter().take(end).skip(beg) {
                            if let Some(sh) = trace_ref(*pos, *oid, seeds, &mut sc) {
                                slot.push(sh);
                            }
                        }
                    }
                });
            }
        });
        per_worker.into_iter().flatten().collect()
    };

    let mut per_pos_traced: Vec<Vec<RawSubjTrace>> = (0..n_act).map(|_| Vec::new()).collect();
    for tr in traced_all {
        per_pos_traced[tr.pos].push(tr);
    }

    let mut out_all: Vec<Vec<SubjectHit>> = Vec::with_capacity(n_act);
    for (pos, mut traced) in per_pos_traced.into_iter().enumerate() {
        traced.sort_by(|a, b| {
            a.best_evalue
                .total_cmp(&b.best_evalue)
                .then(b.best_bitscore.total_cmp(&a.best_bitscore))
                .then(a.subj_oid.cmp(&b.subj_oid))
        });
        if traced.len() > cfg.max_target_seqs {
            traced.truncate(cfg.max_target_seqs);
        }
        let qi = active_indices[pos];
        let job = &jobs[qi];
        let pssm = &states[qi].cur_pssm;
        let mut results = Vec::with_capacity(traced.len());
        for tr in traced {
            let s_seq = target_db.seq_slice(tr.subj_oid);
            let (sseqid, stitle) = target_db.header_id_and_title(tr.subj_oid);
            let mut hsps = Vec::with_capacity(tr.hsps.len());
            for (evalue, bitscore, aln) in tr.hsps {
                let pident = if aln.align_len > 0 {
                    100.0 * (aln.nident as f64) / (aln.align_len as f64)
                } else {
                    0.0
                };
                let qcovhsp = (((aln.q_end - aln.q_start) as f64 * 100.0)
                    / (pssm.q_len.max(1) as f64))
                    .round() as usize;
                let (btop, qseq, sseq) = format_btop_and_seqs(
                    &job.seq,
                    s_seq,
                    &aln,
                    cfg.outfmt.need_btop,
                    cfg.outfmt.need_seqs,
                );
                let (q_aln, mid_aln, s_aln) = if cfg.outfmt.need_pairwise {
                    format_pairwise_strings(pssm, s_seq, &aln)
                } else {
                    (Vec::new(), Vec::new(), Vec::new())
                };
                let fh = FinalHsp {
                    qseqid: job.id.clone(),
                    qtitle: job.title.clone(),
                    sseqid: sseqid.clone(),
                    stitle: stitle.clone(),
                    pident,
                    length: aln.align_len,
                    nident: aln.nident,
                    positive: aln.positive,
                    mismatch: aln.mismatch,
                    gapopen: aln.gapopen,
                    gaps: aln.gaps,
                    qstart: aln.q_start + 1,
                    qend: aln.q_end,
                    sstart: aln.s_start + 1,
                    send: aln.s_end,
                    evalue,
                    bitscore,
                    score: aln.raw_score,
                    qlen: pssm.q_len,
                    slen: s_seq.len(),
                    qcovs: tr.qcovs,
                    qcovhsp,
                    btop,
                    qseq,
                    sseq,
                    q_aln,
                    mid_aln,
                    s_aln,
                    subj_oid: tr.subj_oid,
                };
                hsps.push((fh, aln));
            }
            results.push(SubjectHit {
                subj_oid: tr.subj_oid,
                best_evalue: tr.best_evalue,
                hsps,
            });
        }
        out_all.push(results);
    }

    Ok(out_all)
}

#[allow(clippy::too_many_arguments)]
fn finish_stage2_and_stage3(
    job: &QueryJob,
    pssm: &Pssm,
    mut raw_hits: Vec<RawHit>,
    target_db: &TargetDb,
    matrix: &ScoreMatrix,
    cfg: &Config,
    num_threads: usize,
    mut cuda: Option<&mut CudaBackend>,
) -> Result<Vec<SubjectHit>, String> {
    if raw_hits.is_empty() {
        return Ok(Vec::new());
    }

    let eff_db_len = cfg.dbsize.unwrap_or(target_db.total_length);
    let search_space = if let Some(sp) = cfg.searchsp {
        sp as f64
    } else {
        let (_, _, sp) =
            matrix.effective_search_space(pssm.q_len as i64, eff_db_len, target_db.num_seqs as i64);
        sp
    };

    let x_drop_gap =
        (cfg.xdrop_gap * std::f64::consts::LN_2 / matrix.gapped.lambda).floor() as i32;
    let x_drop_gap_final =
        (cfg.xdrop_gap_final * std::f64::consts::LN_2 / matrix.gapped.lambda).floor() as i32;
    let gapped_cutoff = matrix.gapped_cutoff(search_space, cfg.evalue);

    // Deterministic sort & per-subject non-overlapping ungapped seed deduplication
    raw_hits.sort_unstable_by(|a, b| {
        a.subj_oid
            .cmp(&b.subj_oid)
            .then(b.score.cmp(&a.score))
            .then(a.q_start.cmp(&b.q_start))
            .then(a.s_start.cmp(&b.s_start))
            .then(a.q_end.cmp(&b.q_end))
            .then(a.s_end.cmp(&b.s_end))
    });

    let mut gap_tasks: Vec<GapTask> = Vec::with_capacity(raw_hits.len().min(65536));
    let mut i = 0usize;
    while i < raw_hits.len() {
        let oid = raw_hits[i].subj_oid;
        let mut j = i + 1;
        while j < raw_hits.len() && raw_hits[j].subj_oid == oid {
            j += 1;
        }
        let s_off = target_db.subj_offsets[oid as usize];
        let s_len = target_db.subj_lens[oid as usize];

        let mut kept: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(6);
        for h in &raw_hits[i..j] {
            let overlaps = kept.iter().any(|&(qs, qe, ss, se)| {
                h.seed_q >= qs && h.seed_q < qe && h.seed_s >= ss && h.seed_s < se
            });
            if !overlaps {
                kept.push((h.q_start, h.q_end, h.s_start, h.s_end));
                gap_tasks.push(GapTask {
                    subj_oid: oid,
                    s_off,
                    s_len,
                    seed_q: h.seed_q,
                    seed_s: h.seed_s,
                    cutoff: gapped_cutoff,
                    _pad0: 0,
                    _pad1: 0,
                });
                if kept.len() >= 6 {
                    break;
                }
            }
        }
        i = j;
    }

    // Stage 2B: Exact Position-Specific Banded Gapped X-Drop
    let mut gap_scores: Vec<i32> = vec![0; gap_tasks.len()];
    if let Some(ref mut gpu) = cuda {
        gpu.gapped_score_batch(
            &gap_tasks,
            matrix.gap_open,
            matrix.gap_extend,
            x_drop_gap,
            &mut gap_scores,
        )?;
        let mut sh = Vec::new();
        let mut se = Vec::new();
        for (idx, sc) in gap_scores.iter_mut().enumerate() {
            if *sc == -2147483647 {
                let t = &gap_tasks[idx];
                let s_seq = target_db.seq_slice(t.subj_oid);
                *sc = simd::pssm_gapped_score(
                    &pssm.scores,
                    pssm.q_len,
                    t.seed_q as usize,
                    s_seq,
                    t.seed_s as usize,
                    matrix.gap_open,
                    matrix.gap_extend,
                    x_drop_gap,
                    &mut sh,
                    &mut se,
                );
            }
        }
    } else if num_threads <= 1 || gap_tasks.len() < 64 {
        let mut sh = Vec::new();
        let mut se = Vec::new();
        for (idx, t) in gap_tasks.iter().enumerate() {
            let s_seq = target_db.seq_slice(t.subj_oid);
            gap_scores[idx] = simd::pssm_gapped_score(
                &pssm.scores,
                pssm.q_len,
                t.seed_q as usize,
                s_seq,
                t.seed_s as usize,
                matrix.gap_open,
                matrix.gap_extend,
                x_drop_gap,
                &mut sh,
                &mut se,
            );
        }
    } else {
        let workers = num_threads.min(gap_tasks.len());
        let chunk_sz = gap_tasks.len().div_ceil(workers);
        let tasks_ref = &gap_tasks;
        let pssm_scores = &pssm.scores;
        let q_len = pssm.q_len;
        let go = matrix.gap_open;
        let ge = matrix.gap_extend;
        std::thread::scope(|scope| {
            for (w_idx, sc_chunk) in gap_scores.chunks_mut(chunk_sz).enumerate() {
                let start = w_idx * chunk_sz;
                let t_slice = &tasks_ref[start..start + sc_chunk.len()];
                scope.spawn(move || {
                    let mut sh = Vec::new();
                    let mut se = Vec::new();
                    for (k, t) in t_slice.iter().enumerate() {
                        let s_seq = target_db.seq_slice(t.subj_oid);
                        sc_chunk[k] = simd::pssm_gapped_score(
                            pssm_scores,
                            q_len,
                            t.seed_q as usize,
                            s_seq,
                            t.seed_s as usize,
                            go,
                            ge,
                            x_drop_gap,
                            &mut sh,
                            &mut se,
                        );
                    }
                });
            }
        });
    }

    type SingleSubjCand = (u32, i32, Vec<(i32, u32, u32)>);
    let mut cand_subjects: Vec<SingleSubjCand> = Vec::new();
    let mut k = 0usize;
    while k < gap_tasks.len() {
        let oid = gap_tasks[k].subj_oid;
        let mut best_sc = i32::MIN;
        let mut seeds: Vec<(i32, u32, u32)> = Vec::new();
        while k < gap_tasks.len() && gap_tasks[k].subj_oid == oid {
            let sc = gap_scores[k];
            if sc >= gapped_cutoff {
                if sc > best_sc {
                    best_sc = sc;
                }
                seeds.push((sc, gap_tasks[k].seed_q, gap_tasks[k].seed_s));
            }
            k += 1;
        }
        if !seeds.is_empty() {
            seeds.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            cand_subjects.push((oid, best_sc, seeds));
        }
    }

    if cand_subjects.is_empty() {
        return Ok(Vec::new());
    }

    cand_subjects.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let max_cands = (cfg.max_target_seqs + 80).max(560);
    if cand_subjects.len() > max_cands {
        cand_subjects.truncate(max_cands);
    }

    // Stage 2C: Final PSSM Traceback + Cached CBS + HSP Filtering
    let cbs_cache = PssmCompCache::build(pssm, matrix);
    struct RawSubjTrace {
        subj_oid: u32,
        best_evalue: f64,
        best_bitscore: f64,
        qcovs: usize,
        hsps: Vec<(f64, f64, AlignmentResult)>,
    }

    let trace_one =
        |oid: u32, seeds: &[(i32, u32, u32)], sc: &mut AlignScratch| -> Option<RawSubjTrace> {
            let s_seq = target_db.seq_slice(oid);
            let mut raw_hsps: Vec<(f64, f64, AlignmentResult)> = Vec::new();
            let max_hsps = cfg.max_hsps.unwrap_or(6);

            for (s_idx, &(s_sc, seed_q, seed_s)) in seeds.iter().enumerate() {
                if s_idx > 0 && s_sc < gapped_cutoff + 8 {
                    break;
                }
                let sq = seed_q as usize;
                let ss = seed_s as usize;
                let already_covered = raw_hsps.iter().any(|(_, _, a)| {
                    sq >= a.q_start && sq < a.q_end && ss >= a.s_start && ss < a.s_end
                });
                if already_covered {
                    continue;
                }
                let aln = align_pssm_traceback_with_scratch(
                    pssm,
                    s_seq,
                    sq,
                    ss,
                    matrix.gap_open,
                    matrix.gap_extend,
                    x_drop_gap_final,
                    sc,
                );
                if aln.align_len == 0 {
                    continue;
                }
                let dup = raw_hsps.iter().any(|(_, _, prev)| {
                    let q_ov = aln
                        .q_end
                        .min(prev.q_end)
                        .saturating_sub(aln.q_start.max(prev.q_start));
                    let s_ov = aln
                        .s_end
                        .min(prev.s_end)
                        .saturating_sub(aln.s_start.max(prev.s_start));
                    let q_min = (aln.q_end - aln.q_start)
                        .min(prev.q_end - prev.q_start)
                        .max(1);
                    let s_min = (aln.s_end - aln.s_start)
                        .min(prev.s_end - prev.s_start)
                        .max(1);
                    q_ov * 2 >= q_min && s_ov * 2 >= s_min
                });
                if dup {
                    continue;
                }

                let qcovhsp_f =
                    100.0 * ((aln.q_end - aln.q_start) as f64) / (pssm.q_len.max(1) as f64);
                if qcovhsp_f < cfg.qcov_hsp_perc {
                    continue;
                }

                let (bitscore, evalue) = cbs_cache.score(
                    aln.raw_score,
                    s_seq,
                    matrix,
                    search_space,
                    cfg.comp_based_stats,
                );
                if evalue <= cfg.evalue {
                    raw_hsps.push((evalue, bitscore, aln));
                }
            }

            if raw_hsps.is_empty() {
                return None;
            }

            raw_hsps.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then(b.1.total_cmp(&a.1))
                    .then(a.2.q_start.cmp(&b.2.q_start))
                    .then(a.2.s_start.cmp(&b.2.s_start))
            });
            if raw_hsps.len() > max_hsps {
                raw_hsps.truncate(max_hsps);
            }

            let mut intervals: Vec<(usize, usize)> =
                raw_hsps.iter().map(|(_, _, a)| (a.q_start, a.q_end)).collect();
            intervals.sort_unstable();
            let mut covered = 0usize;
            let mut cur_s = 0usize;
            let mut cur_e = 0usize;
            for (s, e) in intervals {
                if s > cur_e {
                    covered += cur_e - cur_s;
                    cur_s = s;
                    cur_e = e;
                } else if e > cur_e {
                    cur_e = e;
                }
            }
            covered += cur_e - cur_s;
            let qcovs = ((covered as f64 * 100.0) / (pssm.q_len.max(1) as f64)).round() as usize;

            Some(RawSubjTrace {
                subj_oid: oid,
                best_evalue: raw_hsps[0].0,
                best_bitscore: raw_hsps[0].1,
                qcovs,
                hsps: raw_hsps,
            })
        };

    let avail_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let s3_threads = num_threads.min(avail_cpus).max(1);

    let mut traced: Vec<RawSubjTrace> = if s3_threads <= 1 || cand_subjects.len() < 16 {
        let mut sc = AlignScratch::default();
        cand_subjects
            .iter()
            .filter_map(|(oid, _, seeds)| trace_one(*oid, seeds, &mut sc))
            .collect()
    } else {
        let workers = s3_threads.min(cand_subjects.len());
        let next_idx = AtomicUsize::new(0);
        let mut per_worker: Vec<Vec<RawSubjTrace>> = (0..workers).map(|_| Vec::new()).collect();
        let cands_ref = &cand_subjects;
        std::thread::scope(|scope| {
            for slot in &mut per_worker {
                let next_ref = &next_idx;
                let trace_ref = &trace_one;
                scope.spawn(move || {
                    let mut sc = AlignScratch::default();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= cands_ref.len() {
                            break;
                        }
                        let (oid, _, ref seeds) = cands_ref[idx];
                        if let Some(sh) = trace_ref(oid, seeds, &mut sc) {
                            slot.push(sh);
                        }
                    }
                });
            }
        });
        per_worker.into_iter().flatten().collect()
    };

    traced.sort_by(|a, b| {
        a.best_evalue
            .total_cmp(&b.best_evalue)
            .then(b.best_bitscore.total_cmp(&a.best_bitscore))
            .then(a.subj_oid.cmp(&b.subj_oid))
    });
    if traced.len() > cfg.max_target_seqs {
        traced.truncate(cfg.max_target_seqs);
    }

    let mut results = Vec::with_capacity(traced.len());
    for tr in traced {
        let s_seq = target_db.seq_slice(tr.subj_oid);
        let (sseqid, stitle) = target_db.header_id_and_title(tr.subj_oid);
        let mut hsps = Vec::with_capacity(tr.hsps.len());
        for (evalue, bitscore, aln) in tr.hsps {
            let pident = if aln.align_len > 0 {
                100.0 * (aln.nident as f64) / (aln.align_len as f64)
            } else {
                0.0
            };
            let qcovhsp =
                (((aln.q_end - aln.q_start) as f64 * 100.0) / (pssm.q_len.max(1) as f64)).round()
                    as usize;
            let (btop, qseq, sseq) = format_btop_and_seqs(
                &job.seq,
                s_seq,
                &aln,
                cfg.outfmt.need_btop,
                cfg.outfmt.need_seqs,
            );
            let (q_aln, mid_aln, s_aln) = if cfg.outfmt.need_pairwise {
                format_pairwise_strings(pssm, s_seq, &aln)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            let fh = FinalHsp {
                qseqid: job.id.clone(),
                qtitle: job.title.clone(),
                sseqid: sseqid.clone(),
                stitle: stitle.clone(),
                pident,
                length: aln.align_len,
                nident: aln.nident,
                positive: aln.positive,
                mismatch: aln.mismatch,
                gapopen: aln.gapopen,
                gaps: aln.gaps,
                qstart: aln.q_start + 1,
                qend: aln.q_end,
                sstart: aln.s_start + 1,
                send: aln.s_end,
                evalue,
                bitscore,
                score: aln.raw_score,
                qlen: pssm.q_len,
                slen: s_seq.len(),
                qcovs: tr.qcovs,
                qcovhsp,
                btop,
                qseq,
                sseq,
                q_aln,
                mid_aln,
                s_aln,
                subj_oid: tr.subj_oid,
            };
            hsps.push((fh, aln));
        }
        results.push(SubjectHit {
            subj_oid: tr.subj_oid,
            best_evalue: tr.best_evalue,
            hsps,
        });
    }

    Ok(results)
}
