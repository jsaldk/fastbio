//! Persistent-DB multi-threaded Pure-CPU SIMD + optional Dual-CUDA PSI-BLAST search engine.
//!
//! Guarantees 100% byte-exact determinism across:
//!   CPU 1t == CPU Nt == scalar == AVX2 == AVX-512 == GPU CU13 == GPU CU12

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::align::{
    align_pssm_traceback_with_scratch, format_btop_and_seqs, AlignScratch, AlignmentResult,
};
use crate::alphabet::AA_SENTINEL;
use crate::blastdb::BlastProtDb;
use crate::cli::{Config, DevicePref, QueryInput};
use crate::comp_stats::PssmCompCache;
use crate::cuda::{CudaBackend, GapTask};
use crate::fasta::{read_msa_fasta, read_protein_fasta};
use crate::lookup::{PssmLookup, NUM_KMER_BUCKETS};
use crate::matrix::{load_matrix, ScoreMatrix};
use crate::output::{write_iteration_hits, write_outfmt7_footer, FinalHsp, OutFmtKind};
use crate::pssm::Pssm;
use crate::seg::seg_mask;
use crate::simd::{self, GroupHit, RawHit};

enum TargetMeta {
    BlastDb(BlastProtDb),
    Fasta { ids: Vec<String>, titles: Vec<String> },
}

/// Persistent decoded protein target database shared across ALL queries and ALL iterations.
type CandSubject = (u32, i32, Vec<(i32, u32, u32)>);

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

/// Entry point for running a PSI-BLAST search according to `Config`.
pub fn run(cfg: &Config) -> Result<(), String> {
    let matrix = load_matrix(&cfg.matrix, cfg.gap_open, cfg.gap_extend)?;
    let target_db = TargetDb::open(cfg)?;

    let jobs: Vec<QueryJob> = match &cfg.input {
        QueryInput::Fasta(path) => {
            let recs = read_protein_fasta(path)?;
            recs.into_iter()
                .map(|r| {
                    let init_pssm = Pssm::from_matrix(&r.seq, &matrix);
                    QueryJob {
                        id: r.id,
                        title: r.title,
                        seq: r.seq,
                        init_pssm,
                    }
                })
                .collect()
        }
        QueryInput::InMsa(path) => {
            let recs = read_msa_fasta(path)?;
            let (id, title, pssm) =
                Pssm::build_from_msa(&recs, cfg.msa_master_idx, &matrix, cfg.pseudocount)?;
            let seq = pssm.query_seq.clone();
            vec![QueryJob {
                id,
                title,
                seq,
                init_pssm: pssm,
            }]
        }
        QueryInput::InPssm(path) => {
            let (id, title, pssm) = Pssm::read_from_file(path, &matrix)?;
            let seq = pssm.query_seq.clone();
            vec![QueryJob {
                id,
                title,
                seq,
                init_pssm: pssm,
            }]
        }
    };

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

    if cfg.show_info {
        eprintln!(
            "[psiblast-fast] backend={} simd={} threads={} db_seqs={} db_res={}",
            if let Some(ref c) = cuda {
                format!("cuda ({}, sm_{}{})", c.device_name, c.cc_major, c.cc_minor)
            } else {
                "cpu".to_string()
            },
            simd::isa_name(),
            cfg.num_threads,
            target_db.num_seqs,
            target_db.total_length
        );
    }

    let mut out_writer: Box<dyn Write> = match &cfg.out {
        Some(p) => Box::new(BufWriter::with_capacity(
            1 << 20,
            File::create(p).map_err(|e| format!("Cannot create '{}': {e}", p.display()))?,
        )),
        None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout())),
    };

    let max_iters = if cfg.num_iterations == 0 {
        100
    } else {
        cfg.num_iterations
    };

    // Use breadth-first multi-query group scanning on Pure CPU when >= 2 queries,
    // sharing 1 DB scan pass across groups of up to 8 active queries (100% bit-exact!).
    let mut total_iter_queries = 0usize;
    let mut last_global_pssm: Option<Pssm> = None;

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
            total_iter_queries += active_indices.len();

            // Stage 1: multi-query group scan in groups of up to 8 queries (bounded L1 diag pool)
            let mut per_active_hits: Vec<Vec<RawHit>> =
                vec![Vec::new(); active_indices.len()];
            run_cpu_group_stage1(
                &jobs,
                &states,
                &active_indices,
                iter,
                &target_db,
                &matrix,
                cfg,
                &mut per_active_hits,
            );

            // Stage 2 + Stage 3 with flat cross-query work-stealing (eliminates straggler tail)
            let round_results: Vec<Vec<SubjectHit>> = finish_stage2_and_stage3_batch(
                &jobs,
                &states,
                &active_indices,
                per_active_hits,
                &target_db,
                &matrix,
                cfg,
            )?;

            // Update PSSM & convergence per active query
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
        }

        // Write buffered results in exact query-by-query order (100% identical to sequential!)
        for (qi, job) in jobs.iter().enumerate() {
            for rec in &states[qi].records {
                write_iteration_hits(
                    &mut out_writer,
                    rec.iter,
                    cfg.num_iterations,
                    &target_db.label,
                    &job.title,
                    &cfg.outfmt,
                    &rec.hsps,
                    rec.converged,
                )?;
            }
        }
        if let Some(last) = states.pop() {
            last_global_pssm = Some(last.cur_pssm);
        }
    } else {
        // Sequential per-query loop (single query on CPU, or opt-in GPU mode)
        for job in &jobs {
            let mut st = QueryState {
                masked_round1: cfg.seg.map(|sp| seg_mask(&job.seq, sp)),
                cur_pssm: job.init_pssm.clone(),
                prev_included: HashSet::new(),
                active: true,
                records: Vec::new(),
            };

            for iter in 1..=max_iters {
                total_iter_queries += 1;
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
                    &cfg.outfmt,
                    &rec.hsps,
                    rec.converged,
                )?;

                if !st.active {
                    break;
                }
            }
            last_global_pssm = Some(st.cur_pssm);
        }
    }

    if cfg.outfmt.kind == OutFmtKind::Tabular7 {
        write_outfmt7_footer(&mut out_writer, total_iter_queries)?;
    }
    out_writer.flush().map_err(|e| e.to_string())?;

    if let (Some(ref p), Some(ref pssm)) = (&cfg.out_ascii_pssm, &last_global_pssm) {
        pssm.write_ascii_pssm(p, &matrix)?;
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

/// Pure-CPU L1D-resident direct-cell multi-query Stage 1 scan:
/// Packs up to 8 active queries (`q_len < 4096`, `diag_pool <= 8192 u16 = 16 KB`) into ONE 32 KB
/// `cell_8000` + compact `uint16_t overflow_u16` + L1D `uint16_t diag_pool`, sharing 1 subject DB
/// pass + 3-mer encoding across all members while staying 100% bit-exact with single-query & GPU!
#[allow(clippy::too_many_arguments)]
fn run_cpu_group_stage1(
    jobs: &[QueryJob],
    states: &[QueryState],
    active_indices: &[usize],
    iter: usize,
    target_db: &TargetDb,
    matrix: &ScoreMatrix,
    cfg: &Config,
    out_per_active: &mut [Vec<RawHit>],
) {
    let _ = jobs;
    if target_db.num_seqs == 0 || active_indices.is_empty() {
        return;
    }
    let eff_db_len = cfg.dbsize.unwrap_or(target_db.total_length);
    let x_drop_ungap =
        (cfg.xdrop_ungap * std::f64::consts::LN_2 / matrix.ungapped.lambda).floor() as i32;
    let win = cfg.window_size.max(0) as usize;
    let n_chunks = target_db.chunk_bounds.len().saturating_sub(1);

    // Build lookups once per active query
    let n_active = active_indices.len();
    let mut lookups: Vec<PssmLookup> = Vec::with_capacity(n_active);
    let mut u_cuts: Vec<i32> = Vec::with_capacity(n_active);
    for &qi in active_indices {
        let pssm = &states[qi].cur_pssm;
        let mask_ref = if iter == 1 && !pssm.is_profile {
            states[qi].masked_round1.as_deref()
        } else {
            None
        };
        lookups.push(PssmLookup::build(pssm, mask_ref, cfg.threshold));
        u_cuts.push(matrix.ungapped_cutoff(pssm.q_len, eff_db_len, cfg.evalue, cfg.gap_trigger));
    }

    // Partition into L1-friendly groups (<= 6 members, q_len < 4096, diag_pool <= 4096 u16 = 8 KB,
    // total entries <= 55000 so overflow_u16 stays <= 65535)
    let mut groups: Vec<Vec<usize>> = Vec::new();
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
        if q_len >= 4096 || ent > 50000 {
            solo.push(pos);
            continue;
        }
        let dsz = (q_len + win + 64).max(128).next_power_of_two();
        if !cur_grp.is_empty()
            && (cur_grp.len() >= 6 || cur_diag + dsz > 4096 || cur_ent + ent > 55000)
        {
            groups.push(std::mem::take(&mut cur_grp));
            cur_diag = 0;
            cur_ent = 0;
        }
        cur_grp.push(pos);
        cur_diag += dsz;
        cur_ent += ent;
    }
    if !cur_grp.is_empty() {
        groups.push(cur_grp);
    }

    // Scan each fast 15-bit packed group
    for grp in groups {
        if grp.len() == 1 && lookups[grp[0]].can_use_fast_cell {
            solo.push(grp[0]);
            continue;
        }
        let m_cnt = grp.len();
        let mut pssm_ptrs: Vec<*const i8> = Vec::with_capacity(m_cnt);
        let mut q_lens: Vec<u32> = Vec::with_capacity(m_cnt);
        let mut g_ucuts: Vec<i32> = Vec::with_capacity(m_cnt);
        let mut diag_offsets: Vec<u32> = Vec::with_capacity(m_cnt);
        let mut diag_masks: Vec<u32> = Vec::with_capacity(m_cnt);
        let mut diag_acc = 0u32;

        for &pos in &grp {
            let qi = active_indices[pos];
            let pssm = &states[qi].cur_pssm;
            pssm_ptrs.push(pssm.scores.as_ptr());
            q_lens.push(pssm.q_len as u32);
            g_ucuts.push(u_cuts[pos]);
            let dsz = ((pssm.q_len + win + 64).max(128).next_power_of_two()) as u32;
            diag_offsets.push(diag_acc);
            diag_masks.push(dsz - 1);
            diag_acc += dsz;
        }

        // Build combined 32 KB direct-cell table (`(m << 12) | q_pos`) + compact overflow_u16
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

        let pssm_addrs: Vec<usize> = pssm_ptrs.iter().map(|&p| p as usize).collect();

        if cfg.num_threads <= 1 || n_chunks <= 1 {
            let mut diag_pool = Vec::new();
            let mut ghits = Vec::new();
            simd::fast_scan_pssm_group_chunk(
                &target_db.subj_concat,
                &target_db.subj_offsets,
                &target_db.subj_lens,
                0,
                target_db.num_seqs as u32,
                &pssm_ptrs,
                &q_lens,
                &g_ucuts,
                &diag_offsets,
                &diag_masks,
                diag_acc,
                &cell_8000,
                &overflow_u16,
                cfg.window_size,
                x_drop_ungap,
                &mut diag_pool,
                &mut ghits,
            );
            for gh in ghits {
                let pos = grp[gh.q_idx as usize];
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
        } else {
            let workers = cfg.num_threads.min(n_chunks);
            let next_chunk = AtomicUsize::new(0);
            let mut per_worker: Vec<Vec<GroupHit>> = (0..workers).map(|_| Vec::new()).collect();
            let subj_concat = &target_db.subj_concat;
            let subj_offsets = &target_db.subj_offsets;
            let subj_lens = &target_db.subj_lens;
            let bounds = &target_db.chunk_bounds;
            let pssm_addrs_ref = &pssm_addrs;
            let q_lens_ref = &q_lens;
            let u_cuts_ref = &g_ucuts;
            let diag_off_ref = &diag_offsets;
            let diag_msk_ref = &diag_masks;
            let cell_ref = &cell_8000;
            let ov_ref = &overflow_u16;
            let win_i32 = cfg.window_size;

            std::thread::scope(|scope| {
                for slot in &mut per_worker {
                    let next_ref = &next_chunk;
                    scope.spawn(move || {
                        let ptrs: Vec<*const i8> =
                            pssm_addrs_ref.iter().map(|&a| a as *const i8).collect();
                        let mut diag_pool = Vec::new();
                        let mut local_buf = Vec::new();
                        loop {
                            let c = next_ref.fetch_add(1, Ordering::Relaxed);
                            if c >= n_chunks {
                                break;
                            }
                            simd::fast_scan_pssm_group_chunk(
                                subj_concat,
                                subj_offsets,
                                subj_lens,
                                bounds[c],
                                bounds[c + 1],
                                &ptrs,
                                q_lens_ref,
                                u_cuts_ref,
                                diag_off_ref,
                                diag_msk_ref,
                                diag_acc,
                                cell_ref,
                                ov_ref,
                                win_i32,
                                x_drop_ungap,
                                &mut diag_pool,
                                &mut local_buf,
                            );
                            slot.extend_from_slice(&local_buf);
                        }
                    });
                }
            });

            for wv in per_worker {
                for gh in wv {
                    let pos = grp[gh.q_idx as usize];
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
        }
    }

    // Any remaining solo queries (singletons or q_len >= 4096)
    for pos in solo {
        let qi = active_indices[pos];
        let pssm = &states[qi].cur_pssm;
        let lk = &lookups[pos];
        let u_cut = u_cuts[pos];
        if cfg.num_threads <= 1 || n_chunks <= 1 {
            let mut diag16 = Vec::new();
            let mut diag32 = Vec::new();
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
                        let mut diag16 = Vec::new();
                        let mut diag32 = Vec::new();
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

    let prof = std::env::var_os("PSIBLAST_FAST_PROFILE").is_some();
    let t0 = std::time::Instant::now();

    let eff_db_len = cfg.dbsize.unwrap_or(target_db.total_length);
    let x_drop_ungap =
        (cfg.xdrop_ungap * std::f64::consts::LN_2 / matrix.ungapped.lambda).floor() as i32;
    let ungapped_cutoff =
        matrix.ungapped_cutoff(pssm.q_len, eff_db_len, cfg.evalue, cfg.gap_trigger);

    let lookup = PssmLookup::build(pssm, masked_query, cfg.threshold);
    let t_lut = t0.elapsed().as_secs_f64() * 1000.0;
    if lookup.entries.is_empty() {
        return Ok(Vec::new());
    }

    let t1_start = std::time::Instant::now();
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
        let n_chunks = target_db.chunk_bounds.len().saturating_sub(1);
        if cfg.num_threads <= 1 || n_chunks <= 1 {
            if lookup.can_use_fast_cell {
                let mut diag16 = Vec::new();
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
                let mut diag_last = Vec::new();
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
            let subj_concat = &target_db.subj_concat;
            let subj_offsets = &target_db.subj_offsets;
            let subj_lens = &target_db.subj_lens;
            let bounds = &target_db.chunk_bounds;
            let pssm_scores = &pssm.scores;
            let q_len = pssm.q_len as u32;
            let pv = &lookup.pv;
            let offsets = &lookup.offsets;
            let entries = &lookup.entries;
            let cell_8000 = &lookup.cell_8000;
            let overflow_u16 = &lookup.overflow_u16;
            let use_fast = lookup.can_use_fast_cell;
            let win = cfg.window_size;

            std::thread::scope(|scope| {
                for slot in &mut per_worker {
                    let next_ref = &next_chunk;
                    scope.spawn(move || {
                        let mut local_buf = Vec::new();
                        let mut diag16 = Vec::new();
                        let mut diag_last = Vec::new();
                        loop {
                            let c = next_ref.fetch_add(1, Ordering::Relaxed);
                            if c >= n_chunks {
                                break;
                            }
                            if use_fast {
                                simd::fast_scan_pssm_chunk(
                                    subj_concat,
                                    subj_offsets,
                                    subj_lens,
                                    bounds[c],
                                    bounds[c + 1],
                                    pssm_scores,
                                    q_len,
                                    cell_8000,
                                    overflow_u16,
                                    win,
                                    x_drop_ungap,
                                    ungapped_cutoff,
                                    &mut diag16,
                                    &mut local_buf,
                                );
                            } else {
                                simd::scan_pssm_chunk(
                                    subj_concat,
                                    subj_offsets,
                                    subj_lens,
                                    bounds[c],
                                    bounds[c + 1],
                                    pssm_scores,
                                    q_len,
                                    pv,
                                    offsets,
                                    entries,
                                    win,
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
            let total: usize = per_worker.iter().map(|v| v.len()).sum();
            raw_hits.reserve(total);
            for v in per_worker {
                raw_hits.extend_from_slice(&v);
            }
        }
    }
    let t1_ms = t1_start.elapsed().as_secs_f64() * 1000.0;
    let n_raw = raw_hits.len();
    let t23 = std::time::Instant::now();
    let res = finish_stage2_and_stage3(
        job,
        pssm,
        raw_hits,
        target_db,
        matrix,
        cfg,
        cfg.num_threads,
        cuda,
    )?;
    if prof {
        eprintln!(
            "[prof] q={} L={} prof={} u_cut={} lut_ent={} raw_hits={} out={} | lut={:.1}ms s1={:.1}ms s2+3={:.1}ms",
            job.id,
            pssm.q_len,
            pssm.is_profile as u8,
            ungapped_cutoff,
            lookup.entries.len(),
            n_raw,
            res.len(),
            t_lut,
            t1_ms,
            t23.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(res)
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

    // ==================== Stage 2: Exact Position-Specific Banded Gapped X-Drop ====================
    let t_s2 = std::time::Instant::now();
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
                let l = simd::pssm_gapped_half(
                    &pssm.scores,
                    pssm.q_len,
                    t.seed_q as usize,
                    s_seq,
                    t.seed_s as usize,
                    -1,
                    matrix.gap_open,
                    matrix.gap_extend,
                    x_drop_gap,
                    &mut sh,
                    &mut se,
                );
                let r = simd::pssm_gapped_half(
                    &pssm.scores,
                    pssm.q_len,
                    t.seed_q as usize,
                    s_seq,
                    t.seed_s as usize,
                    1,
                    matrix.gap_open,
                    matrix.gap_extend,
                    x_drop_gap,
                    &mut sh,
                    &mut se,
                );
                *sc = l + r;
            }
        }
    } else if num_threads <= 1 || gap_tasks.len() < 64 {
        let mut sh = Vec::new();
        let mut se = Vec::new();
        for (idx, t) in gap_tasks.iter().enumerate() {
            let s_seq = target_db.seq_slice(t.subj_oid);
            let l = simd::pssm_gapped_half(
                &pssm.scores,
                pssm.q_len,
                t.seed_q as usize,
                s_seq,
                t.seed_s as usize,
                -1,
                matrix.gap_open,
                matrix.gap_extend,
                x_drop_gap,
                &mut sh,
                &mut se,
            );
            let r = simd::pssm_gapped_half(
                &pssm.scores,
                pssm.q_len,
                t.seed_q as usize,
                s_seq,
                t.seed_s as usize,
                1,
                matrix.gap_open,
                matrix.gap_extend,
                x_drop_gap,
                &mut sh,
                &mut se,
            );
            gap_scores[idx] = l + r;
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
                        let l = simd::pssm_gapped_half(
                            pssm_scores,
                            q_len,
                            t.seed_q as usize,
                            s_seq,
                            t.seed_s as usize,
                            -1,
                            go,
                            ge,
                            x_drop_gap,
                            &mut sh,
                            &mut se,
                        );
                        let r = simd::pssm_gapped_half(
                            pssm_scores,
                            q_len,
                            t.seed_q as usize,
                            s_seq,
                            t.seed_s as usize,
                            1,
                            go,
                            ge,
                            x_drop_gap,
                            &mut sh,
                            &mut se,
                        );
                        sc_chunk[k] = l + r;
                    }
                });
            }
        });
    }

    // Group surviving Stage-2 seeds by subject OID
    let mut cand_subjects: Vec<CandSubject> = Vec::new();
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

    // ==================== Stage 3: Final PSSM Traceback + Cached CBS + HSP Filtering ====================
    let s2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
    let t_s3 = std::time::Instant::now();
    let cbs_cache = PssmCompCache::build(pssm, matrix);
    struct RawSubjTrace {
        subj_oid: u32,
        best_evalue: f64,
        best_bitscore: f64,
        qcovs: usize,
        hsps: Vec<(f64, f64, AlignmentResult)>,
    }

    let trace_one = |oid: u32,
                     seeds: &[(i32, u32, u32)],
                     sc: &mut AlignScratch|
     -> Option<RawSubjTrace> {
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
                let q_ov = aln.q_end.min(prev.q_end).saturating_sub(aln.q_start.max(prev.q_start));
                let s_ov = aln.s_end.min(prev.s_end).saturating_sub(aln.s_start.max(prev.s_start));
                let q_min = (aln.q_end - aln.q_start).min(prev.q_end - prev.q_start).max(1);
                let s_min = (aln.s_end - aln.s_start).min(prev.s_end - prev.s_start).max(1);
                q_ov * 2 >= q_min && s_ov * 2 >= s_min
            });
            if dup {
                continue;
            }

            let qcovhsp_f = 100.0 * ((aln.q_end - aln.q_start) as f64) / (pssm.q_len.max(1) as f64);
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

    if std::env::var_os("PSIBLAST_FAST_PROFILE").is_some() {
        eprintln!(
            "  [s23] tasks={} cands={} s2={:.1}ms s3={:.1}ms s3_thr={}",
            gap_tasks.len(),
            cand_subjects.len(),
            s2_ms,
            t_s3.elapsed().as_secs_f64() * 1000.0,
            s3_threads
        );
    }

    // Materialize FinalHsp + lazy `.phr` ASN.1 header parsing ONLY for final surviving hits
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

/// Cross-query flat work-stealing Stage 2 & Stage 3 batch executor for Pure-CPU multi-query runs.
/// Eliminates tail-latency stragglers (15 cores idle waiting for 1 heavy query) while keeping
/// 100% byte-exact deterministic output identical to single-query and 1-thread execution.
#[allow(clippy::too_many_arguments)]
fn finish_stage2_and_stage3_batch(
    jobs: &[QueryJob],
    states: &[QueryState],
    active_indices: &[usize],
    mut per_active_hits: Vec<Vec<RawHit>>,
    target_db: &TargetDb,
    matrix: &ScoreMatrix,
    cfg: &Config,
) -> Result<Vec<Vec<SubjectHit>>, String> {
    let n_active = active_indices.len();
    if cfg.num_threads <= 1 || n_active <= 1 {
        let mut out = Vec::with_capacity(n_active);
        for (pos, raw_hits) in per_active_hits.into_iter().enumerate() {
            let qi = active_indices[pos];
            out.push(finish_stage2_and_stage3(
                &jobs[qi],
                &states[qi].cur_pssm,
                raw_hits,
                target_db,
                matrix,
                cfg,
                cfg.num_threads,
                None,
            )?);
        }
        return Ok(out);
    }

    let eff_db_len = cfg.dbsize.unwrap_or(target_db.total_length);
    let x_drop_gap =
        (cfg.xdrop_gap * std::f64::consts::LN_2 / matrix.gapped.lambda).floor() as i32;
    let x_drop_gap_final =
        (cfg.xdrop_gap_final * std::f64::consts::LN_2 / matrix.gapped.lambda).floor() as i32;
    let max_cands = (cfg.max_target_seqs + 80).max(560);
    let max_hsps = cfg.max_hsps.unwrap_or(6);
    let avail_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let num_threads = cfg.num_threads.min(avail_cpus).max(1);

    // Phase A: deterministic sort + seed dedup per active query
    struct QStage2Meta {
        search_space: f64,
        gapped_cutoff: i32,
        gap_tasks: Vec<GapTask>,
        gap_scores: Vec<std::sync::atomic::AtomicI32>,
    }

    let mut metas: Vec<QStage2Meta> = Vec::with_capacity(n_active);
    let mut gap_work: Vec<(usize, usize, usize)> = Vec::new();
    const GAP_CHUNK: usize = 128;

    for (pos, raw_hits) in per_active_hits.iter_mut().enumerate() {
        let qi = active_indices[pos];
        let pssm = &states[qi].cur_pssm;
        let search_space = if let Some(sp) = cfg.searchsp {
            sp as f64
        } else {
            let (_, _, sp) = matrix.effective_search_space(
                pssm.q_len as i64,
                eff_db_len,
                target_db.num_seqs as i64,
            );
            sp
        };
        let gapped_cutoff = matrix.gapped_cutoff(search_space, cfg.evalue);

        if raw_hits.is_empty() {
            metas.push(QStage2Meta {
                search_space,
                gapped_cutoff,
                gap_tasks: Vec::new(),
                gap_scores: Vec::new(),
            });
            continue;
        }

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
        raw_hits.clear();

        let n_tasks = gap_tasks.len();
        let mut gap_scores = Vec::with_capacity(n_tasks);
        for _ in 0..n_tasks {
            gap_scores.push(std::sync::atomic::AtomicI32::new(0));
        }
        let mut s = 0usize;
        while s < n_tasks {
            let e = (s + GAP_CHUNK).min(n_tasks);
            gap_work.push((pos, s, e));
            s = e;
        }
        metas.push(QStage2Meta {
            search_space,
            gapped_cutoff,
            gap_tasks,
            gap_scores,
        });
    }

    // Schedule heavy queries first (LPT) so large task lists finish early.
    gap_work.sort_by_key(|&(pos, _, _)| std::cmp::Reverse(metas[pos].gap_tasks.len()));

    // Phase B: ONE flat work-stealing Stage-2 scope across ALL active queries
    if !gap_work.is_empty() {
        let workers = num_threads.min(gap_work.len());
        let next_w = AtomicUsize::new(0);
        let work_ref = &gap_work;
        let metas_ref = &metas;
        let go = matrix.gap_open;
        let ge = matrix.gap_extend;
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let next_ref = &next_w;
                scope.spawn(move || {
                    let mut sh = Vec::new();
                    let mut se = Vec::new();
                    loop {
                        let w_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if w_idx >= work_ref.len() {
                            break;
                        }
                        let (pos, beg, end) = work_ref[w_idx];
                        let qi = active_indices[pos];
                        let pssm = &states[qi].cur_pssm;
                        let m = &metas_ref[pos];
                        for idx in beg..end {
                            let t = &m.gap_tasks[idx];
                            let s_seq = target_db.seq_slice(t.subj_oid);
                            let l = simd::pssm_gapped_half(
                                &pssm.scores,
                                pssm.q_len,
                                t.seed_q as usize,
                                s_seq,
                                t.seed_s as usize,
                                -1,
                                go,
                                ge,
                                x_drop_gap,
                                &mut sh,
                                &mut se,
                            );
                            let r = simd::pssm_gapped_half(
                                &pssm.scores,
                                pssm.q_len,
                                t.seed_q as usize,
                                s_seq,
                                t.seed_s as usize,
                                1,
                                go,
                                ge,
                                x_drop_gap,
                                &mut sh,
                                &mut se,
                            );
                            m.gap_scores[idx].store(l + r, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
    }

    // Phase C: group surviving Stage-2 seeds into per-query candidate subjects + build CBS caches
    struct QStage3Meta {
        cand_subjects: Vec<CandSubject>,
        cbs_cache: PssmCompCache,
        search_space: f64,
        gapped_cutoff: i32,
    }
    struct RawSubjTrace {
        subj_oid: u32,
        best_evalue: f64,
        best_bitscore: f64,
        qcovs: usize,
        hsps: Vec<(f64, f64, AlignmentResult)>,
    }

    let mut s3_metas: Vec<QStage3Meta> = Vec::with_capacity(n_active);
    let mut trace_work: Vec<(usize, usize, usize)> = Vec::new();
    const TRACE_CHUNK: usize = 16;

    for (pos, m) in metas.into_iter().enumerate() {
        let mut cand_subjects: Vec<CandSubject> = Vec::new();
        let mut k = 0usize;
        while k < m.gap_tasks.len() {
            let oid = m.gap_tasks[k].subj_oid;
            let mut best_sc = i32::MIN;
            let mut seeds: Vec<(i32, u32, u32)> = Vec::new();
            while k < m.gap_tasks.len() && m.gap_tasks[k].subj_oid == oid {
                let sc = m.gap_scores[k].load(Ordering::Relaxed);
                if sc >= m.gapped_cutoff {
                    if sc > best_sc {
                        best_sc = sc;
                    }
                    seeds.push((sc, m.gap_tasks[k].seed_q, m.gap_tasks[k].seed_s));
                }
                k += 1;
            }
            if !seeds.is_empty() {
                seeds.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                cand_subjects.push((oid, best_sc, seeds));
            }
        }
        cand_subjects.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        if cand_subjects.len() > max_cands {
            cand_subjects.truncate(max_cands);
        }

        let qi = active_indices[pos];
        let cbs_cache = PssmCompCache::build(&states[qi].cur_pssm, matrix);
        let n_cands = cand_subjects.len();
        let mut s = 0usize;
        while s < n_cands {
            let e = (s + TRACE_CHUNK).min(n_cands);
            trace_work.push((pos, s, e));
            s = e;
        }
        s3_metas.push(QStage3Meta {
            cand_subjects,
            cbs_cache,
            search_space: m.search_space,
            gapped_cutoff: m.gapped_cutoff,
        });
    }

    trace_work.sort_by_key(|&(pos, _, _)| std::cmp::Reverse(s3_metas[pos].cand_subjects.len()));

    // Phase D: ONE flat work-stealing Stage-3 traceback scope across ALL active queries
    let mut per_q_traced: Vec<Vec<RawSubjTrace>> = (0..n_active).map(|_| Vec::new()).collect();
    if !trace_work.is_empty() {
        let workers = num_threads.min(trace_work.len());
        let next_w = AtomicUsize::new(0);
        let mut per_worker: Vec<Vec<(usize, RawSubjTrace)>> =
            (0..workers).map(|_| Vec::new()).collect();
        let work_ref = &trace_work;
        let s3_ref = &s3_metas;

        std::thread::scope(|scope| {
            for slot in &mut per_worker {
                let next_ref = &next_w;
                scope.spawn(move || {
                    let mut sc = AlignScratch::default();
                    loop {
                        let w_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if w_idx >= work_ref.len() {
                            break;
                        }
                        let (pos, beg, end) = work_ref[w_idx];
                        let qi = active_indices[pos];
                        let pssm = &states[qi].cur_pssm;
                        let sm = &s3_ref[pos];

                        for idx in beg..end {
                            let (oid, _, ref seeds) = sm.cand_subjects[idx];
                            let s_seq = target_db.seq_slice(oid);
                            let mut raw_hsps: Vec<(f64, f64, AlignmentResult)> = Vec::new();
                            for (s_idx, &(s_sc, seed_q, seed_s)) in seeds.iter().enumerate() {
                                if s_idx > 0 && s_sc < sm.gapped_cutoff + 8 {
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
                                    &mut sc,
                                );
                                if aln.align_len == 0 {
                                    continue;
                                }
                                let dup = raw_hsps.iter().any(|(_, _, prev)| {
                                    let q_ov = aln.q_end.min(prev.q_end).saturating_sub(aln.q_start.max(prev.q_start));
                                    let s_ov = aln.s_end.min(prev.s_end).saturating_sub(aln.s_start.max(prev.s_start));
                                    let q_min = (aln.q_end - aln.q_start).min(prev.q_end - prev.q_start).max(1);
                                    let s_min = (aln.s_end - aln.s_start).min(prev.s_end - prev.s_start).max(1);
                                    q_ov * 2 >= q_min && s_ov * 2 >= s_min
                                });
                                if dup {
                                    continue;
                                }
                                let qcovhsp_f = 100.0 * ((aln.q_end - aln.q_start) as f64) / (pssm.q_len.max(1) as f64);
                                if qcovhsp_f < cfg.qcov_hsp_perc {
                                    continue;
                                }
                                let (bitscore, evalue) = sm.cbs_cache.score(
                                    aln.raw_score,
                                    s_seq,
                                    matrix,
                                    sm.search_space,
                                    cfg.comp_based_stats,
                                );
                                if evalue <= cfg.evalue {
                                    raw_hsps.push((evalue, bitscore, aln));
                                }
                            }
                            if raw_hsps.is_empty() {
                                continue;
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
                            let qcovs =
                                ((covered as f64 * 100.0) / (pssm.q_len.max(1) as f64)).round() as usize;

                            slot.push((
                                pos,
                                RawSubjTrace {
                                    subj_oid: oid,
                                    best_evalue: raw_hsps[0].0,
                                    best_bitscore: raw_hsps[0].1,
                                    qcovs,
                                    hsps: raw_hsps,
                                },
                            ));
                        }
                    }
                });
            }
        });

        for wv in per_worker {
            for (pos, tr) in wv {
                per_q_traced[pos].push(tr);
            }
        }
    }

    // Phase E: deterministic sort + lazy `.phr` materialization per active query
    let mut out = Vec::with_capacity(n_active);
    for (pos, mut traced) in per_q_traced.into_iter().enumerate() {
        let qi = active_indices[pos];
        let job = &jobs[qi];
        let pssm = &states[qi].cur_pssm;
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
                    (((aln.q_end - aln.q_start) as f64 * 100.0) / (pssm.q_len.max(1) as f64))
                        .round() as usize;
                let (btop, qseq, sseq) = format_btop_and_seqs(
                    &job.seq,
                    s_seq,
                    &aln,
                    cfg.outfmt.need_btop,
                    cfg.outfmt.need_seqs,
                );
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
        out.push(results);
    }

    Ok(out)
}
