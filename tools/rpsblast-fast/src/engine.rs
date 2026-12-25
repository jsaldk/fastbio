//! Parallel CPU SIMD + GPU Reverse PSI-BLAST search engine for `rpsblast` and `rpstblastn`.
//! Produces 100% deterministic, byte-exact identical output across 1t/Nt/scalar/AVX2/AVX-512/GPU.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrd};
use std::thread;

use crate::alphabet::{ascii_to_ncbistdaa, ncbistdaa_to_ascii, AA_SIZE};
use crate::cuda::{CudaBackend, RpsCudaHit};
use crate::fasta::FastaRecord;
use crate::gencode::{frame_aa_to_dna_coords, translate_dna, Strand};
use crate::karlin::{
    comp_based_scale_ratio, effective_search_space, min_raw_score_for_evalue, query_composition,
    score_to_bits_and_evalue, ungapped_cutoff_score,
};
use crate::lookup::{ChunkLookup, RpsLookupIndex, DIAG_RING_SIZE};
use crate::matrix::{matrix_karlin_params, KarlinParams};
use crate::rpsdb::RpsDb;
use crate::seg::{seg_mask, SegConfig};
use crate::simd::{gapped_pssm_xdrop, ungapped_xdrop_batch, GappedScratch, RpsUngapResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramMode {
    RpsBlast,
    RpsTblastn,
    MakeProfileDb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Debug)]
pub struct SearchOpts {
    pub program: ProgramMode,
    pub db_prefix: String,
    pub query_path: String,
    pub out_path: String,
    pub outfmt: String,
    pub evalue: f64,
    pub max_target_seqs: usize,
    pub max_hsps: Option<usize>,
    pub qcov_hsp_perc: f64,
    pub seg: SegConfig,
    pub soft_masking: bool,
    pub lcase_masking: bool,
    pub comp_based_stats: u8, // 0 or 1
    pub num_threads: usize,
    pub window_size: i32,
    pub xdrop_ungap_bits: f64,
    pub xdrop_gap_bits: f64,
    pub xdrop_gap_final_bits: f64,
    pub ungapped_only: bool,
    pub query_gencode: u32,
    pub strand: Strand,
    pub query_loc: Option<(usize, usize)>,
    pub parse_deflines: bool,
    pub dbsize: Option<u64>,
    pub searchsp: Option<u64>,
    pub sorthits: u8,
    pub sorthsps: u8,
    pub num_descriptions: usize,
    pub num_alignments: usize,
    pub line_length: usize,
    pub word_threshold: f64,
    pub device: DeviceMode,
}

impl Default for SearchOpts {
    fn default() -> Self {
        Self {
            program: ProgramMode::RpsBlast,
            db_prefix: String::new(),
            query_path: "-".to_string(),
            out_path: "-".to_string(),
            outfmt: "0".to_string(),
            evalue: 10.0,
            max_target_seqs: 500,
            max_hsps: None,
            qcov_hsp_perc: 0.0,
            seg: SegConfig::default(),
            soft_masking: false,
            lcase_masking: false,
            comp_based_stats: 1,
            num_threads: 1,
            window_size: 40,
            xdrop_ungap_bits: 7.0,
            xdrop_gap_bits: 15.0,
            xdrop_gap_final_bits: 25.0,
            ungapped_only: false,
            query_gencode: 1,
            strand: Strand::Both,
            query_loc: None,
            parse_deflines: false,
            dbsize: None,
            searchsp: None,
            sorthits: 0,
            sorthsps: 0,
            num_descriptions: 500,
            num_alignments: 250,
            line_length: 60,
            word_threshold: 9.82,
            device: DeviceMode::Cpu,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Hsp {
    pub prof_id: usize,
    pub raw_score: i32,
    pub bitscore: f64,
    pub evalue: f64,
    pub qstart: usize, // 1-based (aa for rpsblast, nt for rpstblastn; reversed for minus strand)
    pub qend: usize,
    pub sstart: usize, // 1-based profile residue
    pub send: usize,
    pub qframe: i8, // 0 for rpsblast; +1,+2,+3,-1,-2,-3 for rpstblastn
    pub length: usize,
    pub identical: usize,
    pub positives: usize,
    pub mismatches: usize,
    pub gapopen: usize,
    pub gaps: usize,
    pub qseq_aln: Vec<u8>,
    pub mid_aln: Vec<u8>,
    pub sseq_aln: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct SubjectHits {
    pub prof_id: usize,
    pub hsps: Vec<Hsp>,
}

#[derive(Clone, Debug)]
pub struct QueryResult {
    pub query_idx: usize,
    pub query_id: String,
    pub query_acc: String,
    pub query_title: String,
    pub query_len: usize, // aa for rpsblast, nt for rpstblastn
    pub eff_searchsp: i64,
    pub subjects: Vec<SubjectHits>,
}

/// One searchable protein unit (either a protein query for rpsblast, or one translated frame for rpstblastn).
struct SearchUnit {
    orig_query_idx: usize,
    frame: i8,         // 0 for rpsblast, +-1..3 for rpstblastn
    orig_len: usize,   // aa for rpsblast, nt for rpstblastn
    aa_seed: Vec<u8>,  // possibly X-masked for seeding
    aa_align: Vec<u8>, // unmasked if soft_masking, else same as aa_seed
    eff_searchsp: i64,
    ungap_cutoff: i32,
    min_gap_score: i32,
}

#[derive(Clone, Copy, Debug)]
struct UngapTrigger {
    prof_id: u32,
    q_start: i32,
    q_end: i32,
    s_start: i32, // 0-based profile-local
    s_end: i32,
    score: i32,
}

pub fn run_search(
    db: &RpsDb,
    queries: &[FastaRecord],
    opts: &SearchOpts,
) -> Result<(Vec<QueryResult>, KarlinParams), String> {
    let is_rpsblast = opts.program == ProgramMode::RpsBlast;
    let params = matrix_karlin_params(&db.matrix_name, db.gap_open, db.gap_extend);
    let min_k = db
        .profiles
        .iter()
        .map(|p| p.karlin_k)
        .fold(f64::INFINITY, f64::min)
        .min(params.k_gap)
        .max(1e-6);
    let min_k_eff = if is_rpsblast { min_k * 1.2 } else { min_k };

    // Build chunked lookup index in parallel
    let lookup = RpsLookupIndex::build(db, opts.word_threshold, opts.num_threads);

    // Prepare SearchUnits (1 per protein query, or up to 6 frames per DNA query)
    let mut units: Vec<SearchUnit> = Vec::with_capacity(if is_rpsblast {
        queries.len()
    } else {
        queries.len() * 6
    });
    let mut query_eff_sp: Vec<i64> = Vec::with_capacity(queries.len());

    for (qi, rec) in queries.iter().enumerate() {
        if is_rpsblast {
            let aa_raw: Vec<u8> = rec.seq.iter().map(|&b| ascii_to_ncbistdaa(b)).collect();
            let mut masked = seg_mask(&aa_raw, opts.seg);
            if opts.lcase_masking {
                for (m, &lc) in masked.iter_mut().zip(rec.lcase_mask.iter()) {
                    if lc {
                        *m = true;
                    }
                }
            }
            let mut aa_seed = aa_raw.clone();
            for (aa, &m) in aa_seed.iter_mut().zip(masked.iter()) {
                if m {
                    *aa = 21; // 'X'
                }
            }
            let aa_len = aa_raw.len();
            let aa_align = if opts.soft_masking {
                aa_raw
            } else {
                aa_seed.clone()
            };
            let eff_sp = effective_search_space(
                aa_len,
                db.total_letters,
                db.profiles.len(),
                &params,
                true,
                opts.dbsize,
                opts.searchsp,
            );
            query_eff_sp.push(eff_sp);
            let ungap_cut = ungapped_cutoff_score(db.scale_factor, &params, eff_sp, opts.evalue);
            let min_gap = min_raw_score_for_evalue(
                opts.evalue,
                db.scale_factor,
                params.lambda_gap,
                min_k_eff,
                eff_sp,
            );
            units.push(SearchUnit {
                orig_query_idx: qi,
                frame: 0,
                orig_len: rec.seq.len(),
                aa_seed,
                aa_align,
                eff_searchsp: eff_sp,
                ungap_cutoff: ungap_cut,
                min_gap_score: min_gap,
            });
        } else {
            let frames = translate_dna(&rec.seq, opts.query_gencode, opts.strand)?;
            let eff_sp = effective_search_space(
                rec.seq.len() / 3,
                db.total_letters,
                db.profiles.len(),
                &params,
                false,
                opts.dbsize,
                opts.searchsp,
            );
            query_eff_sp.push(eff_sp);
            let ungap_cut = ungapped_cutoff_score(db.scale_factor, &params, eff_sp, opts.evalue);
            let min_gap = min_raw_score_for_evalue(
                opts.evalue,
                db.scale_factor,
                params.lambda_gap,
                min_k_eff,
                eff_sp,
            );
            for fr in frames {
                let masked = seg_mask(&fr.aa_stdaa, opts.seg);
                let mut aa_seed = fr.aa_stdaa.clone();
                for (aa, &m) in aa_seed.iter_mut().zip(masked.iter()) {
                    if m {
                        *aa = 21;
                    }
                }
                let aa_align = if opts.soft_masking {
                    fr.aa_stdaa
                } else {
                    aa_seed.clone()
                };
                units.push(SearchUnit {
                    orig_query_idx: qi,
                    frame: fr.frame,
                    orig_len: fr.dna_len,
                    aa_seed,
                    aa_align,
                    eff_searchsp: eff_sp,
                    ungap_cutoff: ungap_cut,
                    min_gap_score: min_gap,
                });
            }
        }
    }

    let xdrop_ungap = ((opts.xdrop_ungap_bits * std::f64::consts::LN_2 / params.lambda_ungap)
        * db.scale_factor)
        .floor() as i32;
    let xdrop_gap = ((opts.xdrop_gap_bits * std::f64::consts::LN_2 / params.lambda_gap)
        * db.scale_factor)
        .floor() as i32;
    let xdrop_gap_final = ((opts.xdrop_gap_final_bits * std::f64::consts::LN_2 / params.lambda_gap)
        * db.scale_factor)
        .floor() as i32;

    // Optional GPU seeding + ungapped X-drop (only loaded when --device gpu or --device auto!)
    let gpu_backend: Option<CudaBackend> = match opts.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(CudaBackend::try_load()?),
        DeviceMode::Auto => CudaBackend::try_load().ok(),
    };

    let max_qlen = units.iter().map(|u| u.aa_seed.len()).max().unwrap_or(0);
    let use_gpu = gpu_backend.is_some()
        && lookup.all_ring_safe
        && opts.window_size <= 95
        && max_qlen <= 32000
        && !units.is_empty()
        && !lookup.chunks.is_empty();

    let gap_open_scaled = ((db.gap_open as f64) * db.scale_factor).round() as i32;
    let gap_ext_scaled = ((db.gap_extend as f64) * db.scale_factor).round() as i32;

    // Collect ungapped triggers (and GPU-filtered preliminary gapped survivors) per unit
    let gpu_gapped_done = use_gpu && !opts.ungapped_only && !opts.soft_masking;
    let unit_triggers: Vec<Vec<UngapTrigger>> = if use_gpu {
        let cuda = gpu_backend.as_ref().unwrap();
        seed_units_gpu(
            cuda,
            db,
            &lookup,
            &units,
            opts,
            xdrop_ungap,
            gpu_gapped_done,
            gap_open_scaled,
            gap_ext_scaled,
            xdrop_gap,
        )?
    } else {
        seed_units_cpu(
            db,
            &lookup,
            &units,
            opts.window_size,
            xdrop_ungap,
            opts.num_threads,
        )
    };

    // Stage 2: Parallel gapped PSSM extension, composition-based rescaling, & exact traceback per unit
    let unit_hsps = extend_units_parallel(
        db,
        &units,
        &unit_triggers,
        opts,
        &params,
        xdrop_gap,
        xdrop_gap_final,
        gpu_gapped_done,
    );

    // Stage 3: Aggregate per original query, filter, sort deterministically
    let mut per_query_hsps: Vec<Vec<Hsp>> = vec![Vec::new(); queries.len()];
    for (u_idx, hsps) in unit_hsps.into_iter().enumerate() {
        let qidx = units[u_idx].orig_query_idx;
        per_query_hsps[qidx].extend(hsps);
    }

    let mut results = Vec::with_capacity(queries.len());
    for (qi, rec) in queries.iter().enumerate() {
        let mut hsps = std::mem::take(&mut per_query_hsps[qi]);
        // Group by prof_id
        hsps.sort_by(|a, b| {
            a.prof_id
                .cmp(&b.prof_id)
                .then_with(|| compare_hsps(a, b, opts.sorthsps))
        });

        let mut subjects: Vec<SubjectHits> = Vec::new();
        for hsp in hsps {
            if let Some(last) = subjects.last_mut() {
                if last.prof_id == hsp.prof_id {
                    // Drop duplicate/strongly overlapping HSPs on the same frame
                    if !is_duplicate_hsp(&last.hsps, &hsp) {
                        last.hsps.push(hsp);
                    }
                    continue;
                }
            }
            subjects.push(SubjectHits {
                prof_id: hsp.prof_id,
                hsps: vec![hsp],
            });
        }

        // Apply max_hsps and qcov_hsp_perc
        for subj in &mut subjects {
            subj.hsps.sort_by(|a, b| compare_hsps(a, b, opts.sorthsps));
            if let Some(max_h) = opts.max_hsps {
                subj.hsps.truncate(max_h);
            }
        }
        if opts.qcov_hsp_perc > 0.0 && !rec.seq.is_empty() {
            let qlen_f = rec.seq.len() as f64;
            subjects.retain_mut(|subj| {
                subj.hsps.retain(|h| {
                    let qspan = h.qstart.abs_diff(h.qend) + 1;
                    (qspan as f64) * 100.0 / qlen_f >= opts.qcov_hsp_perc
                });
                !subj.hsps.is_empty()
            });
        }

        // Sort subjects deterministically (by best HSP evalue/bitscore, tie-break by prof_id)
        subjects.sort_by(|a, b| compare_subjects(a, b, opts.sorthits));
        subjects.truncate(opts.max_target_seqs);

        results.push(QueryResult {
            query_idx: qi,
            query_id: rec.id.clone(),
            query_acc: rec.acc.clone(),
            query_title: rec.title.clone(),
            query_len: rec.seq.len(),
            eff_searchsp: query_eff_sp[qi],
            subjects,
        });
    }

    Ok((results, params))
}

#[allow(clippy::too_many_arguments)]
fn seed_units_gpu(
    cuda: &CudaBackend,
    db: &RpsDb,
    lookup: &RpsLookupIndex,
    units: &[SearchUnit],
    opts: &SearchOpts,
    xdrop_ungap: i32,
    run_gapped_filter: bool,
    gap_open_scaled: i32,
    gap_ext_scaled: i32,
    xdrop_gap: i32,
) -> Result<Vec<Vec<UngapTrigger>>, String> {
    let (c_starts, c_ends, flat_off, flat_hits) = lookup.flatten_for_gpu();
    let handle = cuda.upload_db(
        &db.pssm,
        db.total_cols() as u32,
        &db.prof_offsets,
        db.profiles.len() as u32,
        &db.col_to_prof,
        &c_starts,
        &c_ends,
        &flat_off,
        &flat_hits,
    )?;

    let is_rpsblast = opts.program == ProgramMode::RpsBlast;
    let mut all_triggers: Vec<Vec<UngapTrigger>> = vec![Vec::new(); units.len()];
    const BATCH_UNITS: usize = 4096;
    let mut start = 0usize;
    while start < units.len() {
        let end = (start + BATCH_UNITS).min(units.len());
        let batch = &units[start..end];

        let total_bytes: usize = batch.iter().map(|u| u.aa_seed.len()).sum();
        let mut qseqs = Vec::with_capacity(total_bytes);
        let mut q_offsets = Vec::with_capacity(batch.len());
        let mut q_lens = Vec::with_capacity(batch.len());
        let mut q_ucut = Vec::with_capacity(batch.len());
        let mut q_gcut = Vec::with_capacity(batch.len());
        for u in batch {
            q_offsets.push(qseqs.len() as u32);
            q_lens.push(u.aa_seed.len() as u32);
            q_ucut.push(u.ungap_cutoff);
            let prelim_cut = if opts.comp_based_stats > 0 || is_rpsblast {
                (u.min_gap_score as f64 * 0.72) as i32
            } else {
                u.min_gap_score - 2
            };
            q_gcut.push(prelim_cut);
            qseqs.extend_from_slice(&u.aa_seed);
        }

        let hits: Vec<RpsCudaHit> = cuda.search_batch(
            &handle,
            &qseqs,
            &q_offsets,
            &q_lens,
            &q_ucut,
            &q_gcut,
            opts.window_size,
            xdrop_ungap,
            run_gapped_filter,
            gap_open_scaled,
            gap_ext_scaled,
            xdrop_gap,
        )?;

        for h in hits {
            let u_idx = start + h.query_idx as usize;
            if u_idx < units.len() {
                all_triggers[u_idx].push(UngapTrigger {
                    prof_id: h.prof_id,
                    q_start: h.q_start,
                    q_end: h.q_end,
                    s_start: h.s_start,
                    s_end: h.s_end,
                    score: h.ungapped_score,
                });
            }
        }
        start = end;
    }

    for trig in &mut all_triggers {
        sort_triggers_canonical(trig);
    }
    Ok(all_triggers)
}

fn seed_units_cpu(
    db: &RpsDb,
    lookup: &RpsLookupIndex,
    units: &[SearchUnit],
    window_size: i32,
    xdrop_ungap: i32,
    num_threads: usize,
) -> Vec<Vec<UngapTrigger>> {
    let n = units.len();
    let mut all_trigs: Vec<Vec<UngapTrigger>> = vec![Vec::new(); n];
    if n == 0 || lookup.chunks.is_empty() {
        return all_trigs;
    }

    // Tile queries into batches of 32 units, iterating chunks on the outer loop of each batch
    // so chunk.offsets (128 KB) + chunk.hits_local_u16 + chunk PSSM remain hot in L2 cache
    // while keeping ample work units for 8-16 thread load balancing.
    const TILE_SIZE: usize = 32;
    let n_tiles = n.div_ceil(TILE_SIZE);
    let workers = num_threads.max(1).min(n_tiles);
    let tile_slots: Vec<std::sync::Mutex<Vec<Vec<UngapTrigger>>>> =
        (0..n_tiles).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    let next_tile = AtomicUsize::new(0);

    thread::scope(|s| {
        for _ in 0..workers {
            let slots_ref = &tile_slots;
            let counter = &next_tile;
            s.spawn(move || {
                // 8 KB u16 diagonal ring buffer (half the L1d footprint of i32[4096]).
                let mut diag_ring = [0u16; DIAG_RING_SIZE];
                let mut diag_large: Vec<i32> = Vec::new();
                let mut base_offset = window_size.max(0) + 16;

                let mut b_qpos: Vec<i32> = Vec::with_capacity(64);
                let mut b_dbpos: Vec<i32> = Vec::with_capacity(64);
                let mut b_ps: Vec<i32> = Vec::with_capacity(64);
                let mut b_pe: Vec<i32> = Vec::with_capacity(64);
                let mut b_pid: Vec<u32> = Vec::with_capacity(64);
                let mut b_dslot: Vec<usize> = Vec::with_capacity(64);
                let mut b_out: Vec<RpsUngapResult> = Vec::with_capacity(64);
                // Flattened 3-mer key buffer across the tile (zero per-query heap allocs).
                let mut tile_keys: Vec<u16> = Vec::with_capacity(TILE_SIZE * 512);
                let mut tile_key_off: Vec<usize> = Vec::with_capacity(TILE_SIZE + 1);

                loop {
                    let ti = counter.fetch_add(1, AtomicOrd::Relaxed);
                    if ti >= n_tiles {
                        break;
                    }
                    let u_start = ti * TILE_SIZE;
                    let u_end = (u_start + TILE_SIZE).min(n);
                    let tlen = u_end - u_start;

                    tile_keys.clear();
                    tile_key_off.clear();
                    tile_key_off.push(0);
                    for u in &units[u_start..u_end] {
                        let qseq = &u.aa_seed;
                        if qseq.len() >= 3 {
                            let mut a0 = (qseq[0] as u16) & 31;
                            let mut a1 = (qseq[1] as u16) & 31;
                            for &b in &qseq[2..] {
                                let a2 = (b as u16) & 31;
                                tile_keys.push((a0 << 10) | (a1 << 5) | a2);
                                a0 = a1;
                                a1 = a2;
                            }
                        }
                        tile_key_off.push(tile_keys.len());
                    }

                    let mut local_trigs: Vec<Vec<UngapTrigger>> = vec![Vec::new(); tlen];

                    // Chunk-outer, query-inner for maximal L2 locality
                    for chunk in &lookup.chunks {
                        if chunk.ring_safe && window_size <= 95 {
                            for li in 0..tlen {
                                let kb = tile_key_off[li];
                                let ke = tile_key_off[li + 1];
                                if kb == ke {
                                    continue;
                                }
                                let keys = &tile_keys[kb..ke];
                                let u = &units[u_start + li];
                                if u.aa_seed.len() <= 32000 {
                                    seed_one_chunk_ring(
                                        db,
                                        chunk,
                                        &u.aa_seed,
                                        keys,
                                        u.ungap_cutoff,
                                        window_size,
                                        xdrop_ungap,
                                        &mut diag_ring,
                                        &mut base_offset,
                                        &mut b_qpos,
                                        &mut b_dbpos,
                                        &mut b_ps,
                                        &mut b_pe,
                                        &mut b_pid,
                                        &mut b_dslot,
                                        &mut b_out,
                                        &mut local_trigs[li],
                                    );
                                } else {
                                    seed_one_chunk_large(
                                        db,
                                        chunk,
                                        &u.aa_seed,
                                        keys,
                                        u.ungap_cutoff,
                                        window_size,
                                        xdrop_ungap,
                                        &mut diag_large,
                                        &mut b_qpos,
                                        &mut b_dbpos,
                                        &mut b_ps,
                                        &mut b_pe,
                                        &mut b_pid,
                                        &mut b_dslot,
                                        &mut b_out,
                                        &mut local_trigs[li],
                                    );
                                }
                            }
                        } else {
                            for li in 0..tlen {
                                let kb = tile_key_off[li];
                                let ke = tile_key_off[li + 1];
                                if kb == ke {
                                    continue;
                                }
                                let keys = &tile_keys[kb..ke];
                                let u = &units[u_start + li];
                                seed_one_chunk_large(
                                    db,
                                    chunk,
                                    &u.aa_seed,
                                    keys,
                                    u.ungap_cutoff,
                                    window_size,
                                    xdrop_ungap,
                                    &mut diag_large,
                                    &mut b_qpos,
                                    &mut b_dbpos,
                                    &mut b_ps,
                                    &mut b_pe,
                                    &mut b_pid,
                                    &mut b_dslot,
                                    &mut b_out,
                                    &mut local_trigs[li],
                                );
                            }
                        }
                    }

                    for trigs in &mut local_trigs {
                        sort_triggers_canonical(trigs);
                    }
                    *slots_ref[ti].lock().unwrap() = local_trigs;
                }
            });
        }
    });

    for (ti, slot) in tile_slots.into_iter().enumerate() {
        let base = ti * TILE_SIZE;
        let vecs = slot.into_inner().unwrap();
        for (li, v) in vecs.into_iter().enumerate() {
            all_trigs[base + li] = v;
        }
    }
    all_trigs
}

/// Inline exact ungapped PSSM X-drop matching csrc/simd_scalar.c bit-for-bit (used when n < 4).
#[inline(always)]
fn ungapped_xdrop_one(
    qseq: &[u8],
    pssm: &[i32],
    q0: i32,
    s0: i32,
    ps: i32,
    pe: i32,
    xdrop: i32,
) -> RpsUngapResult {
    let qlen = qseq.len() as i32;
    let mut score = 0i32;
    let mut best_l = 0i32;
    let mut best_ql = q0 + 1;
    let mut best_sl = s0 + 1;

    let mut qi = q0;
    let mut si = s0;
    while qi >= 0 && si >= ps {
        let aa = unsafe { *qseq.get_unchecked(qi as usize) } as usize;
        score += unsafe { *pssm.get_unchecked((si as usize) * AA_SIZE + aa) };
        if score > best_l {
            best_l = score;
            best_ql = qi;
            best_sl = si;
        } else if score < best_l - xdrop {
            break;
        }
        qi -= 1;
        si -= 1;
    }

    score = best_l;
    let mut best = best_l;
    let mut best_qr = q0;
    let mut best_sr = s0;

    qi = q0 + 1;
    si = s0 + 1;
    while qi < qlen && si < pe {
        let aa = unsafe { *qseq.get_unchecked(qi as usize) } as usize;
        score += unsafe { *pssm.get_unchecked((si as usize) * AA_SIZE + aa) };
        if score > best {
            best = score;
            best_qr = qi;
            best_sr = si;
        } else if score < best - xdrop {
            break;
        }
        qi += 1;
        si += 1;
    }

    RpsUngapResult {
        score: best,
        q_start: best_ql,
        q_end: best_qr,
        s_start: best_sl,
        s_end: best_sr,
    }
}

#[allow(clippy::too_many_arguments)]
fn seed_one_chunk_ring(
    db: &RpsDb,
    chunk: &ChunkLookup,
    qseq: &[u8],
    q_keys: &[u16],
    cutoff: i32,
    window_size: i32,
    xdrop_ungap: i32,
    diag_ring: &mut [u16; DIAG_RING_SIZE],
    base_offset: &mut i32,
    b_qpos: &mut Vec<i32>,
    b_dbpos: &mut Vec<i32>,
    b_ps: &mut Vec<i32>,
    b_pe: &mut Vec<i32>,
    b_pid: &mut Vec<u32>,
    b_dslot: &mut Vec<usize>,
    b_out: &mut Vec<RpsUngapResult>,
    out_trigs: &mut Vec<UngapTrigger>,
) {
    let qlen = qseq.len() as i32;
    let guard = window_size.max(0) + 16;
    if *base_offset > 65000 - qlen - window_size - 64 {
        diag_ring.fill(0);
        *base_offset = guard;
    }
    let q_origin = *base_offset;
    *base_offset += qlen + guard;

    let c_start = chunk.col_start;
    let lut_off = &chunk.offsets;
    let lut_hits_u16 = &chunk.hits_local_u16;
    let prof_off = &db.prof_offsets;
    let c2p = &db.col_to_prof;
    let n_keys = q_keys.len();

    for k_idx in 0..n_keys {
        let key_u = unsafe { *q_keys.get_unchecked(k_idx) } as usize;
        let h_beg = unsafe { *lut_off.get_unchecked(key_u) } as usize;
        let h_end = unsafe { *lut_off.get_unchecked(key_u + 1) } as usize;

        #[cfg(target_arch = "x86_64")]
        if k_idx + 1 < n_keys {
            let next_key = unsafe { *q_keys.get_unchecked(k_idx + 1) } as usize;
            let next_beg = unsafe { *lut_off.get_unchecked(next_key) } as usize;
            if next_beg < lut_hits_u16.len() {
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        lut_hits_u16.as_ptr().add(next_beg) as *const i8,
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }

        if h_beg == h_end {
            continue;
        }

        let qi = k_idx + 2;
        let qi_i32 = qi as i32;
        let qi_u32 = qi as u32;
        let vq = q_origin + qi_i32;
        let vq_u16 = vq as u16;
        let hits = unsafe { lut_hits_u16.get_unchecked(h_beg..h_end) };

        if window_size == 0 {
            b_qpos.clear();
            b_dbpos.clear();
            b_ps.clear();
            b_pe.clear();
            b_pid.clear();
            b_dslot.clear();
            for &db_loc_u16 in hits {
                let db_local = db_loc_u16 as u32;
                let dslot = (db_local.wrapping_sub(qi_u32) as usize) & (DIAG_RING_SIZE - 1);
                if (unsafe { *diag_ring.get_unchecked(dslot) } as i32) >= vq {
                    continue;
                }
                let db_pos = c_start + db_local;
                let pid = unsafe { *c2p.get_unchecked(db_pos as usize) };
                b_qpos.push(qi_i32);
                b_dbpos.push(db_pos as i32);
                b_ps.push(unsafe { *prof_off.get_unchecked(pid as usize) } as i32);
                b_pe.push(unsafe { *prof_off.get_unchecked(pid as usize + 1) } as i32 - 1);
                b_pid.push(pid);
                b_dslot.push(dslot);
            }
            flush_ungap_batch(
                qseq, &db.pssm, cutoff, xdrop_ungap, q_origin, diag_ring,
                b_qpos, b_dbpos, b_ps, b_pe, b_pid, b_dslot, b_out, out_trigs,
            );
        } else {
            let mut n_trig = 0usize;
            for &db_loc_u16 in hits {
                let db_local = db_loc_u16 as u32;
                let dslot = (db_local.wrapping_sub(qi_u32) as usize) & (DIAG_RING_SIZE - 1);
                let prev = unsafe { *diag_ring.get_unchecked(dslot) } as i32;
                let diff = vq - prev;
                // Because q_origin advances by qlen + window_size + 16, every entry from
                // an earlier query satisfies diff > window_size.
                if diff <= window_size {
                    if diff >= 3 {
                        if n_trig == 0 {
                            b_qpos.clear();
                            b_dbpos.clear();
                            b_ps.clear();
                            b_pe.clear();
                            b_pid.clear();
                            b_dslot.clear();
                        }
                        let db_pos = c_start + db_local;
                        let pid = unsafe { *c2p.get_unchecked(db_pos as usize) };
                        b_qpos.push(qi_i32);
                        b_dbpos.push(db_pos as i32);
                        b_ps.push(unsafe { *prof_off.get_unchecked(pid as usize) } as i32);
                        b_pe.push(unsafe { *prof_off.get_unchecked(pid as usize + 1) } as i32 - 1);
                        b_pid.push(pid);
                        b_dslot.push(dslot);
                        n_trig += 1;
                    }
                    continue;
                }
                unsafe { *diag_ring.get_unchecked_mut(dslot) = vq_u16 };
            }
            if n_trig > 0 {
                flush_ungap_batch(
                    qseq, &db.pssm, cutoff, xdrop_ungap, q_origin, diag_ring,
                    b_qpos, b_dbpos, b_ps, b_pe, b_pid, b_dslot, b_out, out_trigs,
                );
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flush_ungap_batch(
    qseq: &[u8],
    pssm: &[i32],
    cutoff: i32,
    xdrop_ungap: i32,
    q_origin: i32,
    diag_ring: &mut [u16; DIAG_RING_SIZE],
    b_qpos: &[i32],
    b_dbpos: &[i32],
    b_ps: &[i32],
    b_pe: &[i32],
    b_pid: &[u32],
    b_dslot: &[usize],
    b_out: &mut Vec<RpsUngapResult>,
    out_trigs: &mut Vec<UngapTrigger>,
) {
    let n = b_qpos.len();
    if n == 0 {
        return;
    }
    if n < 8 {
        for i in 0..n {
            let r = ungapped_xdrop_one(
                qseq,
                pssm,
                unsafe { *b_qpos.get_unchecked(i) },
                unsafe { *b_dbpos.get_unchecked(i) },
                unsafe { *b_ps.get_unchecked(i) },
                unsafe { *b_pe.get_unchecked(i) },
                xdrop_ungap,
            );
            unsafe { *diag_ring.get_unchecked_mut(*b_dslot.get_unchecked(i)) = (q_origin + r.q_end) as u16 };
            if r.score >= cutoff {
                out_trigs.push(UngapTrigger {
                    prof_id: unsafe { *b_pid.get_unchecked(i) },
                    q_start: r.q_start,
                    q_end: r.q_end,
                    s_start: r.s_start - unsafe { *b_ps.get_unchecked(i) },
                    s_end: r.s_end - unsafe { *b_ps.get_unchecked(i) },
                    score: r.score,
                });
            }
        }
    } else {
        if b_out.len() < n {
            b_out.resize(n, RpsUngapResult::default());
        }
        ungapped_xdrop_batch(qseq, pssm, b_qpos, b_dbpos, b_ps, b_pe, xdrop_ungap, &mut b_out[..n]);
        for i in 0..n {
            let r = unsafe { *b_out.get_unchecked(i) };
            unsafe { *diag_ring.get_unchecked_mut(*b_dslot.get_unchecked(i)) = (q_origin + r.q_end) as u16 };
            if r.score >= cutoff {
                out_trigs.push(UngapTrigger {
                    prof_id: unsafe { *b_pid.get_unchecked(i) },
                    q_start: r.q_start,
                    q_end: r.q_end,
                    s_start: r.s_start - unsafe { *b_ps.get_unchecked(i) },
                    s_end: r.s_end - unsafe { *b_ps.get_unchecked(i) },
                    score: r.score,
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn seed_one_chunk_large(
    db: &RpsDb,
    chunk: &ChunkLookup,
    qseq: &[u8],
    q_keys: &[u16],
    cutoff: i32,
    window_size: i32,
    xdrop_ungap: i32,
    diag_large: &mut Vec<i32>,
    b_qpos: &mut Vec<i32>,
    b_dbpos: &mut Vec<i32>,
    b_ps: &mut Vec<i32>,
    b_pe: &mut Vec<i32>,
    b_pid: &mut Vec<u32>,
    b_dslot: &mut Vec<usize>,
    b_out: &mut Vec<RpsUngapResult>,
    out_trigs: &mut Vec<UngapTrigger>,
) {
    let qlen = qseq.len();
    let chunk_cols = (chunk.col_end - chunk.col_start) as usize;
    let need = chunk_cols + qlen + 4;
    diag_large.clear();
    diag_large.resize(need, -1);

    let c_start = chunk.col_start;
    let lut_off = &chunk.offsets;
    let lut_hits = &chunk.hits;
    let prof_off = &db.prof_offsets;
    let c2p = &db.col_to_prof;

    for (k_idx, &key) in q_keys.iter().enumerate() {
        let key_u = key as usize;
        let h_beg = lut_off[key_u] as usize;
        let h_end = lut_off[key_u + 1] as usize;
        if h_beg == h_end {
            continue;
        }

        let qi = k_idx + 2;
        let qi_i32 = qi as i32;
        b_qpos.clear();
        b_dbpos.clear();
        b_ps.clear();
        b_pe.clear();
        b_pid.clear();
        b_dslot.clear();

        for &db_pos in &lut_hits[h_beg..h_end] {
            let db_local = (db_pos - c_start) as usize;
            let dslot = db_local + qlen - qi;
            let prev = diag_large[dslot];

            if window_size == 0 {
                if prev >= qi_i32 {
                    continue;
                }
                let pid = c2p[db_pos as usize];
                b_qpos.push(qi_i32);
                b_dbpos.push(db_pos as i32);
                b_ps.push(prof_off[pid as usize] as i32);
                b_pe.push(prof_off[pid as usize + 1] as i32 - 1);
                b_pid.push(pid);
                b_dslot.push(dslot);
            } else {
                if prev >= 0 {
                    let diff = qi_i32 - prev;
                    if diff >= 3 && diff <= window_size {
                        let pid = c2p[db_pos as usize];
                        b_qpos.push(qi_i32);
                        b_dbpos.push(db_pos as i32);
                        b_ps.push(prof_off[pid as usize] as i32);
                        b_pe.push(prof_off[pid as usize + 1] as i32 - 1);
                        b_pid.push(pid);
                        b_dslot.push(dslot);
                        continue;
                    }
                    if diff < 3 {
                        continue;
                    }
                }
                diag_large[dslot] = qi_i32;
            }
        }

        if !b_qpos.is_empty() {
            let n = b_qpos.len();
            if b_out.len() < n {
                b_out.resize(n, RpsUngapResult::default());
            }
            ungapped_xdrop_batch(
                qseq,
                &db.pssm,
                b_qpos,
                b_dbpos,
                b_ps,
                b_pe,
                xdrop_ungap,
                &mut b_out[..n],
            );
            for i in 0..n {
                let r = b_out[i];
                diag_large[b_dslot[i]] = r.q_end;
                if r.score >= cutoff {
                    out_trigs.push(UngapTrigger {
                        prof_id: b_pid[i],
                        q_start: r.q_start,
                        q_end: r.q_end,
                        s_start: r.s_start - b_ps[i],
                        s_end: r.s_end - b_ps[i],
                        score: r.score,
                    });
                }
            }
        }
    }
}

fn sort_triggers_canonical(trigs: &mut [UngapTrigger]) {
    trigs.sort_unstable_by(|a, b| {
        a.prof_id
            .cmp(&b.prof_id)
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.q_start.cmp(&b.q_start))
            .then_with(|| a.s_start.cmp(&b.s_start))
            .then_with(|| a.q_end.cmp(&b.q_end))
            .then_with(|| a.s_end.cmp(&b.s_end))
    });
}

#[allow(clippy::too_many_arguments)]
fn extend_units_parallel(
    db: &RpsDb,
    units: &[SearchUnit],
    unit_triggers: &[Vec<UngapTrigger>],
    opts: &SearchOpts,
    params: &KarlinParams,
    xdrop_gap: i32,
    xdrop_gap_final: i32,
    gpu_gapped_done: bool,
) -> Vec<Vec<Hsp>> {
    let n = units.len();
    let workers = opts.num_threads.max(1).min(n.max(1));
    let slots: Vec<std::sync::Mutex<Vec<Hsp>>> =
        (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    let next_idx = AtomicUsize::new(0);

    let gap_open_scaled = ((db.gap_open as f64) * db.scale_factor).round() as i32;
    let gap_ext_scaled = ((db.gap_extend as f64) * db.scale_factor).round() as i32;
    let is_rpsblast = opts.program == ProgramMode::RpsBlast;

    thread::scope(|s| {
        for _ in 0..workers {
            let slots_ref = &slots;
            let counter = &next_idx;
            s.spawn(move || {
                let mut scratch = GappedScratch::new(1024);
                let mut trace_scratch = TraceScratch::new(1024);
                let mut rescaled_buf: Vec<i32> = Vec::new();
                loop {
                    let ui = counter.fetch_add(1, AtomicOrd::Relaxed);
                    if ui >= n {
                        break;
                    }
                    let trigs = &unit_triggers[ui];
                    if trigs.is_empty() {
                        continue;
                    }
                    let u = &units[ui];
                    // In NCBI rpsblast, -comp_based_stats 0 uses Schäffer (1999) query-composition
                    // lambda rescaling, while rpstblastn -comp_based_stats 0 uses raw PSSM scores.
                    let q_probs = if opts.comp_based_stats > 0 || is_rpsblast {
                        Some(query_composition(&u.aa_align))
                    } else {
                        None
                    };

                    let mut out_hsps: Vec<Hsp> = Vec::new();

                    // Group triggers by prof_id (already sorted by prof_id then descending ungapped score)
                    let mut idx = 0usize;
                    while idx < trigs.len() {
                        let pid = trigs[idx].prof_id as usize;
                        let mut end = idx + 1;
                        while end < trigs.len() && trigs[end].prof_id as usize == pid {
                            end += 1;
                        }
                        let prof = &db.profiles[pid];
                        let prof_pssm = &db.pssm[prof.col_offset * AA_SIZE
                            ..(prof.col_offset + prof.len) * AA_SIZE];

                        // Track already-found HSP boxes for this (unit, prof_id) to skip redundant triggers
                        let mut found_boxes: Vec<(i32, i32, i32, i32)> = Vec::new();
                        let mut comp_ratio: Option<f64> = None;

                        for t in &trigs[idx..end] {
                            let q_mid = (t.q_start + t.q_end) / 2;
                            let s_mid = (t.s_start + t.s_end) / 2;

                            // Skip trigger if its seed lies inside an already-found HSP
                            if found_boxes.iter().any(|&(qs, qe, ss, se)| {
                                q_mid >= qs && q_mid <= qe && s_mid >= ss && s_mid <= se
                            }) {
                                continue;
                            }

                            if opts.ungapped_only {
                                let (bits, ev) = score_to_bits_and_evalue(
                                    t.score,
                                    db.scale_factor,
                                    params.lambda_ungap,
                                    params.k_ungap,
                                    false,
                                    u.eff_searchsp,
                                );
                                if ev <= opts.evalue {
                                    found_boxes.push((t.q_start, t.q_end, t.s_start, t.s_end));
                                    out_hsps.push(build_ungapped_hsp(
                                        u,
                                        pid,
                                        prof,
                                        prof_pssm,
                                        t.q_start as usize,
                                        t.q_end as usize,
                                        t.s_start as usize,
                                        t.s_end as usize,
                                        t.score,
                                        bits,
                                        ev,
                                    ));
                                }
                                continue;
                            }

                            // Choose midpoint of the ungapped segment as gapped anchor
                            let (q_seed, s_seed) = best_seed_anchor(
                                &u.aa_align,
                                prof_pssm,
                                t.q_start,
                                t.q_end,
                                t.s_start,
                            );

                            // Preliminary gapped X-drop (skipped if already filtered bit-identically on GPU!)
                            if !gpu_gapped_done {
                                let fwd = gapped_pssm_xdrop(
                                    &u.aa_align,
                                    prof_pssm,
                                    prof.len,
                                    q_seed,
                                    s_seed,
                                    1,
                                    gap_open_scaled,
                                    gap_ext_scaled,
                                    xdrop_gap,
                                    &mut scratch,
                                );
                                let bwd = gapped_pssm_xdrop(
                                    &u.aa_align,
                                    prof_pssm,
                                    prof.len,
                                    q_seed,
                                    s_seed,
                                    -1,
                                    gap_open_scaled,
                                    gap_ext_scaled,
                                    xdrop_gap,
                                    &mut scratch,
                                );
                                let prelim_score = fwd.score + bwd.score;
                                let qb = q_seed - bwd.best_q;
                                let qe = q_seed + fwd.best_q - 1;
                                let sb = s_seed - bwd.best_s;
                                let se = s_seed + fwd.best_s - 1;

                                if qe < qb || se < sb {
                                    continue;
                                }

                                let prelim_cutoff = if opts.comp_based_stats > 0 || is_rpsblast {
                                    (u.min_gap_score as f64 * 0.72) as i32
                                } else {
                                    u.min_gap_score - 2
                                };
                                if prelim_score < prelim_cutoff {
                                    continue;
                                }
                            }

                            // Select PSSM for final gapped alignment + exact traceback
                            let active_pssm: &[i32] = if let Some(ref qp) = q_probs {
                                let ratio = *comp_ratio.get_or_insert_with(|| {
                                    let r = comp_based_scale_ratio(
                                        qp,
                                        prof_pssm,
                                        prof.len,
                                        db.scale_factor,
                                        params.lambda_ungap,
                                    );
                                    if (r - 1.0).abs() > 1e-4 {
                                        rescaled_buf.clear();
                                        rescaled_buf.reserve(prof_pssm.len());
                                        for &v in prof_pssm {
                                            if v <= -30000 {
                                                rescaled_buf.push(v);
                                            } else {
                                                rescaled_buf.push(((v as f64) * r).round() as i32);
                                            }
                                        }
                                    }
                                    r
                                });
                                if (ratio - 1.0).abs() > 1e-4 {
                                    &rescaled_buf
                                } else {
                                    prof_pssm
                                }
                            } else {
                                prof_pssm
                            };

                            // Final gapped X-drop with exact traceback
                            let aln = gapped_xdrop_traceback(
                                &u.aa_align,
                                active_pssm,
                                &prof.seq_stdaa,
                                prof.len,
                                q_seed as usize,
                                s_seed as usize,
                                gap_open_scaled,
                                gap_ext_scaled,
                                xdrop_gap_final,
                                &mut trace_scratch,
                            );
                            if aln.length == 0 {
                                continue;
                            }
                            found_boxes.push((
                                aln.q_start0 as i32,
                                aln.q_end0 as i32,
                                aln.s_start0 as i32,
                                aln.s_end0 as i32,
                            ));

                            let (bits, ev) = score_to_bits_and_evalue(
                                aln.score,
                                db.scale_factor,
                                params.lambda_gap,
                                prof.karlin_k,
                                is_rpsblast,
                                u.eff_searchsp,
                            );
                            if ev > opts.evalue {
                                continue;
                            }

                            let (qstart, qend) = if u.frame == 0 {
                                (aln.q_start0 + 1, aln.q_end0 + 1)
                            } else {
                                frame_aa_to_dna_coords(u.frame, u.orig_len, aln.q_start0, aln.q_end0)
                            };

                            out_hsps.push(Hsp {
                                prof_id: pid,
                                raw_score: ((aln.score as f64) / db.scale_factor).round() as i32,
                                bitscore: bits,
                                evalue: ev,
                                qstart,
                                qend,
                                sstart: aln.s_start0 + 1,
                                send: aln.s_end0 + 1,
                                qframe: u.frame,
                                length: aln.length,
                                identical: aln.identical,
                                positives: aln.positives,
                                mismatches: aln.mismatches,
                                gapopen: aln.gapopen,
                                gaps: aln.gaps,
                                qseq_aln: aln.qseq_aln,
                                mid_aln: aln.mid_aln,
                                sseq_aln: aln.sseq_aln,
                            });
                        }

                        idx = end;
                    }

                    *slots_ref[ui].lock().unwrap() = out_hsps;
                }
            });
        }
    });

    slots.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

/// Pick the midpoint of an ungapped hit to serve as gapped alignment anchor.
#[inline]
fn best_seed_anchor(
    _qseq: &[u8],
    _prof_pssm: &[i32],
    q_start: i32,
    q_end: i32,
    s_start: i32,
) -> (i32, i32) {
    let len = (q_end - q_start + 1).max(1);
    let mid = len / 2;
    (q_start + mid, s_start + mid)
}

#[allow(clippy::too_many_arguments)]
fn build_ungapped_hsp(
    u: &SearchUnit,
    pid: usize,
    prof: &crate::rpsdb::ProfileMeta,
    prof_pssm: &[i32],
    q0: usize,
    q1: usize,
    s0: usize,
    s1: usize,
    score: i32,
    bitscore: f64,
    evalue: f64,
) -> Hsp {
    let length = q1 - q0 + 1;
    let mut qseq_aln = Vec::with_capacity(length);
    let mut mid_aln = Vec::with_capacity(length);
    let mut sseq_aln = Vec::with_capacity(length);
    let mut identical = 0usize;
    let mut positives = 0usize;
    let mut mismatches = 0usize;
    for k in 0..length {
        let qa = u.aa_align[q0 + k];
        let sa = prof.seq_stdaa[s0 + k];
        let qc = ncbistdaa_to_ascii(qa);
        let sc = ncbistdaa_to_ascii(sa);
        let psc = prof_pssm[(s0 + k) * AA_SIZE + qa as usize];
        qseq_aln.push(qc);
        sseq_aln.push(sc);
        if qa == sa && qa != 21 && qa != 0 {
            identical += 1;
            positives += 1;
            mid_aln.push(qc);
        } else {
            mismatches += 1;
            if psc > 0 {
                positives += 1;
                mid_aln.push(b'+');
            } else {
                mid_aln.push(b' ');
            }
        }
    }
    let (qstart, qend) = if u.frame == 0 {
        (q0 + 1, q1 + 1)
    } else {
        frame_aa_to_dna_coords(u.frame, u.orig_len, q0, q1)
    };
    Hsp {
        prof_id: pid,
        raw_score: score,
        bitscore,
        evalue,
        qstart,
        qend,
        sstart: s0 + 1,
        send: s1 + 1,
        qframe: u.frame,
        length,
        identical,
        positives,
        mismatches,
        gapopen: 0,
        gaps: 0,
        qseq_aln,
        mid_aln,
        sseq_aln,
    }
}

struct TraceResult {
    score: i32,
    q_start0: usize,
    q_end0: usize,
    s_start0: usize,
    s_end0: usize,
    length: usize,
    identical: usize,
    positives: usize,
    mismatches: usize,
    gapopen: usize,
    gaps: usize,
    qseq_aln: Vec<u8>,
    mid_aln: Vec<u8>,
    sseq_aln: Vec<u8>,
}

struct TraceScratch {
    prev_h: Vec<i32>,
    curr_h: Vec<i32>,
    prev_e: Vec<i32>,
    curr_e: Vec<i32>,
    row_jlo: Vec<usize>,
    row_jhi: Vec<usize>,
    row_off: Vec<usize>,
    tb_data: Vec<u8>,
    b_ops: Vec<u8>,
    f_ops: Vec<u8>,
}

impl TraceScratch {
    fn new(cap: usize) -> Self {
        let n = cap.max(128);
        Self {
            prev_h: Vec::with_capacity(n),
            curr_h: Vec::with_capacity(n),
            prev_e: Vec::with_capacity(n),
            curr_e: Vec::with_capacity(n),
            row_jlo: Vec::with_capacity(n),
            row_jhi: Vec::with_capacity(n),
            row_off: Vec::with_capacity(n),
            tb_data: Vec::with_capacity(n * 32),
            b_ops: Vec::with_capacity(n),
            f_ops: Vec::with_capacity(n),
        }
    }
}

/// Exact affine-gap PSSM X-drop traceback (forward + backward from anchor `(q_seed, s_seed)`).
/// Uses compact per-row banded traceback arrays for O(L * band) memory & time.
#[allow(clippy::too_many_arguments)]
fn gapped_xdrop_traceback(
    qseq: &[u8],
    prof_pssm: &[i32],
    prof_cons: &[u8],
    slen: usize,
    q_seed: usize,
    s_seed: usize,
    gap_open: i32,
    gap_extend: i32,
    xdrop: i32,
    scratch: &mut TraceScratch,
) -> TraceResult {
    let mut b_ops = std::mem::take(&mut scratch.b_ops);
    let mut f_ops = std::mem::take(&mut scratch.f_ops);
    let (b_score, b_q, b_s) = xdrop_trace_one_dir(
        qseq, prof_pssm, slen, q_seed, s_seed, false, gap_open, gap_extend, xdrop, scratch, &mut b_ops,
    );
    let (f_score, f_q, _f_s) = xdrop_trace_one_dir(
        qseq, prof_pssm, slen, q_seed, s_seed, true, gap_open, gap_extend, xdrop, scratch, &mut f_ops,
    );

    let total_score = b_score + f_score;
    if b_q == 0 && f_q == 0 {
        scratch.b_ops = b_ops;
        scratch.f_ops = f_ops;
        return TraceResult {
            score: 0,
            q_start0: 0,
            q_end0: 0,
            s_start0: 0,
            s_end0: 0,
            length: 0,
            identical: 0,
            positives: 0,
            mismatches: 0,
            gapopen: 0,
            gaps: 0,
            qseq_aln: Vec::new(),
            mid_aln: Vec::new(),
            sseq_aln: Vec::new(),
        };
    }

    // Assemble alignment ops from left to right:
    // b_ops are ordered from (q_seed-b_q, s_seed-b_s) -> (q_seed, s_seed)
    // f_ops are ordered from (q_seed, s_seed) -> (q_seed+f_q, s_seed+f_s)
    // Op codes: 0 = Match/Mismatch (dq=1, ds=1), 1 = Gap in subject (dq=1, ds=0), 2 = Gap in query (dq=0, ds=1)
    let total_len = b_ops.len() + f_ops.len();
    let mut qseq_aln = Vec::with_capacity(total_len);
    let mut mid_aln = Vec::with_capacity(total_len);
    let mut sseq_aln = Vec::with_capacity(total_len);

    let q_start0 = q_seed - b_q;
    let s_start0 = s_seed - b_s;
    let mut qc = q_start0;
    let mut sc = s_start0;

    let mut identical = 0usize;
    let mut positives = 0usize;
    let mut mismatches = 0usize;
    let mut gapopen = 0usize;
    let mut gaps = 0usize;
    let mut prev_op = 0u8;

    for &op in b_ops.iter().chain(f_ops.iter()) {
        match op {
            0 => {
                let qa = qseq[qc];
                let sa = prof_cons[sc];
                let qch = ncbistdaa_to_ascii(qa);
                let sch = ncbistdaa_to_ascii(sa);
                let psc = prof_pssm[sc * AA_SIZE + qa as usize];
                qseq_aln.push(qch);
                sseq_aln.push(sch);
                if qa == sa && qa != 21 && qa != 0 {
                    identical += 1;
                    positives += 1;
                    mid_aln.push(qch);
                } else {
                    mismatches += 1;
                    if psc > 0 {
                        positives += 1;
                        mid_aln.push(b'+');
                    } else {
                        mid_aln.push(b' ');
                    }
                }
                qc += 1;
                sc += 1;
            }
            1 => {
                // Gap in subject (consume query residue)
                if prev_op != 1 {
                    gapopen += 1;
                }
                gaps += 1;
                qseq_aln.push(ncbistdaa_to_ascii(qseq[qc]));
                mid_aln.push(b' ');
                sseq_aln.push(b'-');
                qc += 1;
            }
            _ => {
                // Gap in query (consume subject residue)
                if prev_op != 2 {
                    gapopen += 1;
                }
                gaps += 1;
                qseq_aln.push(b'-');
                mid_aln.push(b' ');
                sseq_aln.push(ncbistdaa_to_ascii(prof_cons[sc]));
                sc += 1;
            }
        }
        prev_op = op;
    }

    scratch.b_ops = b_ops;
    scratch.f_ops = f_ops;

    let q_end0 = qc.saturating_sub(1);
    let s_end0 = sc.saturating_sub(1);

    TraceResult {
        score: total_score,
        q_start0,
        q_end0,
        s_start0,
        s_end0,
        length: qseq_aln.len(),
        identical,
        positives,
        mismatches,
        gapopen,
        gaps,
        qseq_aln,
        mid_aln,
        sseq_aln,
    }
}

/// Banded affine-gap X-drop DP + exact traceback in one direction.
/// Bit encoding per cell:
///   bits 0..2: H source (0 = diag M, 1 = E vertical/gap-in-subject, 2 = F horizontal/gap-in-query)
///   bit 2: E came from E-extend (1) vs H-open (0)
///   bit 3: F came from F-extend (1) vs H-open (0)
#[allow(clippy::too_many_arguments)]
fn xdrop_trace_one_dir(
    qseq: &[u8],
    prof_pssm: &[i32],
    slen: usize,
    q_seed: usize,
    s_seed: usize,
    forward: bool,
    gap_open: i32,
    gap_extend: i32,
    xdrop: i32,
    scratch: &mut TraceScratch,
    ops: &mut Vec<u8>,
) -> (i32, usize, usize) {
    const NEG_INF: i32 = -1_000_000_000;
    ops.clear();
    let max_i = if forward { qseq.len() - q_seed } else { q_seed };
    let max_j = if forward { slen - s_seed } else { s_seed };
    if max_i == 0 || max_j == 0 {
        return (0, 0, 0);
    }

    let gap_oe = gap_open + gap_extend;
    let need = max_j + 2;
    scratch.prev_h.clear();
    scratch.prev_h.resize(need, NEG_INF);
    scratch.curr_h.clear();
    scratch.curr_h.resize(need, NEG_INF);
    scratch.prev_e.clear();
    scratch.prev_e.resize(need, NEG_INF);
    scratch.curr_e.clear();
    scratch.curr_e.resize(need, NEG_INF);

    let prev_h = &mut scratch.prev_h;
    let curr_h = &mut scratch.curr_h;
    let prev_e = &mut scratch.prev_e;
    let curr_e = &mut scratch.curr_e;
    let row_jlo = &mut scratch.row_jlo;
    let row_jhi = &mut scratch.row_jhi;
    let row_off = &mut scratch.row_off;
    let tb_data = &mut scratch.tb_data;

    row_jlo.clear();
    row_jhi.clear();
    row_off.clear();
    tb_data.clear();

    // Row 0
    prev_h[0] = 0;
    let mut j_lo = 0usize;
    let mut j_hi = 0usize;
    row_jlo.push(0);
    row_off.push(0);
    tb_data.push(0);
    for (j, slot) in prev_h.iter_mut().enumerate().take(max_j + 1).skip(1) {
        let v = -(gap_open + gap_extend * j as i32);
        if v < -xdrop {
            break;
        }
        *slot = v;
        j_hi = j;
        tb_data.push(if j == 1 { 2 } else { 2 | 8 });
    }
    row_jhi.push(j_hi);

    let mut best_score = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    for i in 1..=max_i {
        let q_idx = if forward { q_seed + i - 1 } else { q_seed - i };
        let q_aa = qseq[q_idx] as usize;

        let mut next_j_lo = max_j + 1;
        let mut next_j_hi = 0usize;
        let mut any_valid = false;
        let mut f_val = NEG_INF;
        let mut f_ext_flag = 0u8;

        let row_start = tb_data.len();
        let mut row_tmp_jlo = j_lo;

        let mut j_start = j_lo;
        if j_start == 0 {
            let h0 = -(gap_open + gap_extend * i as i32);
            let thresh = best_score - xdrop;
            if h0 >= thresh {
                curr_h[0] = h0;
                curr_e[0] = h0;
                f_val = h0 - gap_oe;
                f_ext_flag = 0;
                next_j_lo = 0;
                next_j_hi = 0;
                any_valid = true;
                tb_data.push(if i == 1 { 1 } else { 1 | 4 });
            } else {
                curr_h[0] = NEG_INF;
                curr_e[0] = NEG_INF;
                f_val = NEG_INF;
                tb_data.push(0);
            }
            j_start = 1;
        }

        let j_limit = (j_hi + 1).min(max_j);
        let mut thresh = best_score - xdrop;

        for j in j_start..=max_j {
            let h_diag = if j > j_lo && j - 1 <= j_hi {
                prev_h[j - 1]
            } else {
                NEG_INF
            };
            let s_idx = if forward { s_seed + j - 1 } else { s_seed - j };
            let sub = prof_pssm[s_idx * AA_SIZE + q_aa];
            let h_m = if h_diag > NEG_INF / 2 {
                h_diag + sub
            } else {
                NEG_INF
            };

            let (e_val, e_ext_bit) = if j >= j_lo && j <= j_hi {
                let e1 = if prev_e[j] > NEG_INF / 2 {
                    prev_e[j] - gap_extend
                } else {
                    NEG_INF
                };
                let e2 = if prev_h[j] > NEG_INF / 2 {
                    prev_h[j] - gap_oe
                } else {
                    NEG_INF
                };
                if e1 >= e2 {
                    (e1, 4u8)
                } else {
                    (e2, 0u8)
                }
            } else {
                (NEG_INF, 0u8)
            };

            let mut h = h_m;
            let mut h_src = 0u8;
            if e_val > h {
                h = e_val;
                h_src = 1u8;
            }
            if f_val > h {
                h = f_val;
                h_src = 2u8;
            }

            let cell_code = h_src | e_ext_bit | f_ext_flag;
            if h < thresh {
                curr_h[j] = NEG_INF;
                curr_e[j] = NEG_INF;
                if any_valid || (j_lo == 0 && j == 1) {
                    tb_data.push(cell_code);
                }
                if f_val > NEG_INF / 2 {
                    f_val -= gap_extend;
                    f_ext_flag = 8u8;
                    if f_val < thresh {
                        f_val = NEG_INF;
                    }
                } else {
                    f_val = NEG_INF;
                }
                if j > j_limit && f_val == NEG_INF {
                    break;
                }
            } else {
                if !any_valid {
                    row_tmp_jlo = j;
                    tb_data.truncate(row_start);
                    any_valid = true;
                }
                tb_data.push(cell_code);
                curr_h[j] = h;
                curr_e[j] = e_val;
                if h > best_score {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                    thresh = best_score - xdrop;
                }
                let f_open = h - gap_oe;
                let f_ext = if f_val > NEG_INF / 2 {
                    f_val - gap_extend
                } else {
                    NEG_INF
                };
                if f_ext >= f_open {
                    f_val = f_ext;
                    f_ext_flag = 8u8;
                } else {
                    f_val = f_open;
                    f_ext_flag = 0u8;
                }
                if j < next_j_lo {
                    next_j_lo = j;
                }
                next_j_hi = j;
            }
        }

        if !any_valid {
            tb_data.truncate(row_start);
            break;
        }

        // Trim trailing dead cells past next_j_hi
        let keep = next_j_hi - row_tmp_jlo + 1;
        tb_data.truncate(row_start + keep);
        row_jlo.push(row_tmp_jlo);
        row_jhi.push(next_j_hi);
        row_off.push(row_start);

        std::mem::swap(prev_h, curr_h);
        std::mem::swap(prev_e, curr_e);
        j_lo = next_j_lo;
        j_hi = next_j_hi;
    }

    if best_score <= 0 || (best_i == 0 && best_j == 0) {
        return (0, 0, 0);
    }

    // Backtrack from (best_i, best_j) to (0, 0)
    ops.reserve(best_i + best_j);
    let mut ci = best_i;
    let mut cj = best_j;
    let mut state = 0u8; // 0 = H, 1 = E (gap in subject), 2 = F (gap in query)

    while ci > 0 || cj > 0 {
        let lo = row_jlo[ci];
        let hi = row_jhi[ci];
        let code = if cj >= lo && cj <= hi {
            tb_data[row_off[ci] + (cj - lo)]
        } else {
            0
        };
        match state {
            0 => {
                let src = code & 3;
                match src {
                    0 => {
                        if ci == 0 || cj == 0 {
                            break;
                        }
                        ops.push(0u8);
                        ci -= 1;
                        cj -= 1;
                    }
                    1 => {
                        if ci == 0 {
                            break;
                        }
                        ops.push(1u8);
                        state = if (code & 4) != 0 { 1 } else { 0 };
                        ci -= 1;
                    }
                    _ => {
                        if cj == 0 {
                            break;
                        }
                        ops.push(2u8);
                        state = if (code & 8) != 0 { 2 } else { 0 };
                        cj -= 1;
                    }
                }
            }
            1 => {
                if ci == 0 {
                    break;
                }
                ops.push(1u8);
                state = if (code & 4) != 0 { 1 } else { 0 };
                ci -= 1;
            }
            _ => {
                if cj == 0 {
                    break;
                }
                ops.push(2u8);
                state = if (code & 8) != 0 { 2 } else { 0 };
                cj -= 1;
            }
        }
    }

    if forward {
        ops.reverse();
    }
    (best_score, best_i, best_j)
}

fn is_duplicate_hsp(existing: &[Hsp], cand: &Hsp) -> bool {
    let (cq0, cq1) = (cand.qstart.min(cand.qend), cand.qstart.max(cand.qend));
    let (cs0, cs1) = (cand.sstart.min(cand.send), cand.sstart.max(cand.send));
    let cq_len = (cq1 - cq0 + 1).max(1);
    let cs_len = (cs1 - cs0 + 1).max(1);

    for e in existing {
        if e.qframe != cand.qframe {
            continue;
        }
        let (eq0, eq1) = (e.qstart.min(e.qend), e.qstart.max(e.qend));
        let (es0, es1) = (e.sstart.min(e.send), e.sstart.max(e.send));
        if eq0 <= cq1 && cq0 <= eq1 && es0 <= cs1 && cs0 <= es1 {
            let q_ov = eq1.min(cq1) - eq0.max(cq0) + 1;
            let s_ov = es1.min(cs1) - es0.max(cs0) + 1;
            if q_ov * 2 >= cq_len && s_ov * 2 >= cs_len {
                return true;
            }
        }
    }
    false
}

fn compare_hsps(a: &Hsp, b: &Hsp, mode: u8) -> Ordering {
    let ord = match mode {
        1 => b.raw_score.cmp(&a.raw_score),
        2 => a.qstart.min(a.qend).cmp(&b.qstart.min(b.qend)),
        3 => {
            let pa = a.identical as f64 / a.length.max(1) as f64;
            let pb = b.identical as f64 / b.length.max(1) as f64;
            pb.total_cmp(&pa)
        }
        4 => a.sstart.cmp(&b.sstart),
        _ => a
            .evalue
            .total_cmp(&b.evalue)
            .then_with(|| b.bitscore.total_cmp(&a.bitscore)),
    };
    ord.then_with(|| b.raw_score.cmp(&a.raw_score))
        .then_with(|| a.qstart.cmp(&b.qstart))
        .then_with(|| a.sstart.cmp(&b.sstart))
        .then_with(|| a.qframe.cmp(&b.qframe))
}

fn compare_subjects(a: &SubjectHits, b: &SubjectHits, mode: u8) -> Ordering {
    let ha = &a.hsps[0];
    let hb = &b.hsps[0];
    let ord = match mode {
        1 => hb.raw_score.cmp(&ha.raw_score),
        2 => {
            let sa: i64 = a.hsps.iter().map(|h| h.raw_score as i64).sum();
            let sb: i64 = b.hsps.iter().map(|h| h.raw_score as i64).sum();
            sb.cmp(&sa)
        }
        3 => {
            let pa = ha.identical as f64 / ha.length.max(1) as f64;
            let pb = hb.identical as f64 / hb.length.max(1) as f64;
            pb.total_cmp(&pa)
        }
        4 => ha.qstart.min(ha.qend).cmp(&hb.qstart.min(hb.qend)),
        _ => ha
            .evalue
            .total_cmp(&hb.evalue)
            .then_with(|| hb.bitscore.total_cmp(&ha.bitscore)),
    };
    ord.then_with(|| hb.raw_score.cmp(&ha.raw_score))
        .then_with(|| a.prof_id.cmp(&b.prof_id))
}
