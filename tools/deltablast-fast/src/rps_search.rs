//! Stage-1 Conserved Domain Search (RPS-BLAST) for DELTA-BLAST:
//! - Parallel chunked 3-mer neighborhood lookup table over `-rpsdb`
//! - Chunk-outer, query-inner tiled two-hit seeding + C11 SIMD ungapped X-drop batch
//! - C11 SIMD affine-gap X-drop + Schäffer (2001) composition-based rescaling + exact traceback
//! - Returns deterministic domain hits passing `-domain_inclusion_ethresh` with exact
//!   `(q_pos, dom_col)` residue correspondences for Stage-1.5 domain-guided PSSM construction.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrd};
use std::thread;

use crate::alphabet::{
    aa_to_ncbistdaa, is_std_ncaa, ncbistdaa_to_ascii, RPS_AA_SIZE, STD_AA_NCAA, STD_AA_PROBS_NCAA,
};
use crate::rpsdb::RpsDb;
use crate::simd::{
    rps_gapped_pssm_xdrop, rps_ungapped_xdrop_batch, RpsGappedScratch, RpsUngapResult,
};

const LUT_SIZE: usize = 32768;
const MAX_CHUNK_COLS: usize = 4000;
const DIAG_RING_SIZE: usize = 4096;
const RPS_NEG_INF: i32 = -1_000_000_000;

#[derive(Clone, Copy, Debug)]
struct RpsKarlinParams {
    lambda_ungap: f64,
    k_ungap: f64,
    lambda_gap: f64,
    k_gap: f64,
    a_gap: f64,
    beta_gap: f64,
}

fn rps_karlin_params(matrix: &str) -> RpsKarlinParams {
    match matrix.to_ascii_uppercase().as_str() {
        "BLOSUM80" => RpsKarlinParams {
            lambda_ungap: 0.3430,
            k_ungap: 0.177,
            lambda_gap: 0.299,
            k_gap: 0.081,
            a_gap: 1.3,
            beta_gap: -20.0,
        },
        "BLOSUM45" => RpsKarlinParams {
            lambda_ungap: 0.2291,
            k_ungap: 0.0924,
            lambda_gap: 0.195,
            k_gap: 0.032,
            a_gap: 2.8,
            beta_gap: -35.0,
        },
        _ => RpsKarlinParams {
            // BLOSUM62 11/1 standard NCBI RPS/BLAST parameters
            lambda_ungap: 0.3176,
            k_ungap: 0.134,
            lambda_gap: 0.267,
            k_gap: 0.041,
            a_gap: 1.90,
            beta_gap: -30.0,
        },
    }
}

#[derive(Clone, Debug)]
pub struct RpsDomainHit {
    pub prof_id: usize,
    pub raw_score: i32,
    pub bitscore: f64,
    pub evalue: f64,
    pub qstart: usize, // 1-based
    pub qend: usize,
    pub sstart: usize, // 1-based profile residue
    pub send: usize,
    pub length: usize,
    pub identical: usize,
    pub positives: usize,
    pub mismatches: usize,
    pub gapopen: usize,
    pub gaps: usize,
    /// Exact 0-based `(query_pos, profile_col)` matched residue pairs from gapped alignment.
    pub aligned_pairs: Vec<(usize, usize)>,
    /// Populated when `-show_domain_hits` is requested.
    pub qseq_aln: Vec<u8>,
    pub mid_aln: Vec<u8>,
    pub sseq_aln: Vec<u8>,
}

struct ChunkLookup {
    col_start: u32,
    col_end: u32,
    ring_safe: bool,
    offsets: Vec<u32>,
    hits: Vec<u32>,
    hits_local_u16: Vec<u16>,
}

pub struct RpsLookupIndex {
    chunks: Vec<ChunkLookup>,
}

impl RpsLookupIndex {
    pub fn build(db: &RpsDb, threshold_bits: f64, num_threads: usize) -> Self {
        let threshold_raw = (threshold_bits * db.scale_factor).floor() as i32;
        let n_profs = db.profiles.len();
        let mut ranges: Vec<(usize, usize, u32, u32, bool)> = Vec::new();
        let mut p = 0usize;
        while p < n_profs {
            let c_start = db.prof_offsets[p];
            let mut p_end = p + 1;
            while p_end < n_profs {
                let next_end = db.prof_offsets[p_end + 1];
                if (next_end - c_start) as usize <= MAX_CHUNK_COLS {
                    p_end += 1;
                } else {
                    break;
                }
            }
            let c_end = db.prof_offsets[p_end];
            let ring_safe = (c_end - c_start) as usize <= MAX_CHUNK_COLS;
            ranges.push((p, p_end, c_start, c_end, ring_safe));
            p = p_end;
        }

        let n_chunks = ranges.len();
        let workers = num_threads.max(1).min(n_chunks.max(1));
        let slots: Vec<std::sync::Mutex<Option<ChunkLookup>>> =
            (0..n_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        let next_idx = AtomicUsize::new(0);

        thread::scope(|s| {
            for _ in 0..workers {
                let ranges_ref = &ranges;
                let slots_ref = &slots;
                let counter = &next_idx;
                s.spawn(move || loop {
                    let ci = counter.fetch_add(1, AtomicOrd::Relaxed);
                    if ci >= ranges_ref.len() {
                        break;
                    }
                    let (ps, pe, cs, ce, ring_safe) = ranges_ref[ci];
                    let chunk = build_one_chunk(db, ps, pe, cs, ce, ring_safe, threshold_raw);
                    *slots_ref[ci].lock().unwrap() = Some(chunk);
                });
            }
        });

        let chunks = slots
            .into_iter()
            .map(|m| m.into_inner().unwrap().unwrap())
            .collect();
        Self { chunks }
    }
}

fn build_one_chunk(
    db: &RpsDb,
    prof_start_idx: usize,
    prof_end_idx: usize,
    col_start: u32,
    col_end: u32,
    ring_safe: bool,
    thresh: i32,
) -> ChunkLookup {
    let mut counts = vec![0u32; LUT_SIZE];
    let mut pairs: Vec<(u16, u32)> = Vec::with_capacity(((col_end - col_start) as usize) * 32);

    for pid in prof_start_idx..prof_end_idx {
        let base = db.prof_offsets[pid] as usize;
        let len = db.profiles[pid].len;
        if len < 3 {
            continue;
        }
        for c in 0..=len - 3 {
            let col0 = &db.pssm[(base + c) * RPS_AA_SIZE..(base + c + 1) * RPS_AA_SIZE];
            let col1 = &db.pssm[(base + c + 1) * RPS_AA_SIZE..(base + c + 2) * RPS_AA_SIZE];
            let col2 = &db.pssm[(base + c + 2) * RPS_AA_SIZE..(base + c + 3) * RPS_AA_SIZE];

            let mut max1 = i32::MIN / 4;
            let mut max2 = i32::MIN / 4;
            for &a in &STD_AA_NCAA {
                max1 = max1.max(col1[a as usize]);
                max2 = max2.max(col2[a as usize]);
            }
            let min_s0 = thresh - max1 - max2;
            let db_pos = (base + c + 2) as u32;

            for &a0 in &STD_AA_NCAA {
                let s0 = col0[a0 as usize];
                if s0 < min_s0 {
                    continue;
                }
                let min_s1 = thresh - s0 - max2;
                let k0 = (a0 as u16) << 10;
                for &a1 in &STD_AA_NCAA {
                    let s1 = col1[a1 as usize];
                    if s1 < min_s1 {
                        continue;
                    }
                    let need2 = thresh - s0 - s1;
                    let k01 = k0 | ((a1 as u16) << 5);
                    for &a2 in &STD_AA_NCAA {
                        if col2[a2 as usize] >= need2 {
                            let key = k01 | (a2 as u16);
                            counts[key as usize] += 1;
                            pairs.push((key, db_pos));
                        }
                    }
                }
            }
        }
    }

    let mut offsets = vec![0u32; LUT_SIZE + 1];
    let mut sum = 0u32;
    for k in 0..LUT_SIZE {
        offsets[k] = sum;
        sum += counts[k];
    }
    offsets[LUT_SIZE] = sum;

    let mut cursor = offsets[..LUT_SIZE].to_vec();
    let mut hits = vec![0u32; sum as usize];
    for (key, db_pos) in pairs {
        let idx = cursor[key as usize] as usize;
        hits[idx] = db_pos;
        cursor[key as usize] += 1;
    }
    let hits_local_u16 = if ring_safe {
        hits.iter().map(|&p| (p - col_start) as u16).collect()
    } else {
        Vec::new()
    };

    ChunkLookup {
        col_start,
        col_end,
        ring_safe,
        offsets,
        hits,
        hits_local_u16,
    }
}

#[derive(Clone, Copy, Debug)]
struct UngapTrigger {
    prof_id: u32,
    q_start: i32,
    q_end: i32,
    s_start: i32,
    s_end: i32,
    score: i32,
}

struct QueryUnit {
    aa_ncaa: Vec<u8>,
    eff_searchsp: i64,
    ungap_cutoff: i32,
    min_gap_score: i32,
}

/// Search ALL queries against `rps_db` in parallel and return per-query domain hits
/// passing `domain_inclusion_ethresh` sorted deterministically (best E-value first).
pub fn search_domains_batch(
    queries_compact: &[&[u8]],
    rps_db: &RpsDb,
    lookup: &RpsLookupIndex,
    domain_inclusion_ethresh: f64,
    num_threads: usize,
    want_aln_strings: bool,
) -> Vec<Vec<RpsDomainHit>> {
    let n = queries_compact.len();
    if n == 0 || rps_db.profiles.is_empty() {
        return vec![Vec::new(); n];
    }

    let params = rps_karlin_params(&rps_db.matrix_name);
    let min_prof_k = rps_db
        .profiles
        .iter()
        .map(|p| p.karlin_k)
        .fold(f64::INFINITY, f64::min)
        .clamp(1e-4, 1.0);

    let xdrop_ungap = ((7.0 * std::f64::consts::LN_2 / params.lambda_ungap) * rps_db.scale_factor)
        .floor() as i32;
    let xdrop_gap =
        ((15.0 * std::f64::consts::LN_2 / params.lambda_gap) * rps_db.scale_factor).floor() as i32;
    let xdrop_gap_final =
        ((25.0 * std::f64::consts::LN_2 / params.lambda_gap) * rps_db.scale_factor).floor() as i32;
    let gap_open_scaled = (rps_db.gap_open as f64 * rps_db.scale_factor).round() as i32;
    let gap_ext_scaled = (rps_db.gap_extend as f64 * rps_db.scale_factor).round() as i32;
    let window_size = 40i32;

    let units: Vec<QueryUnit> = queries_compact
        .iter()
        .map(|q| {
            let aa_ncaa: Vec<u8> = q.iter().map(|&c| aa_to_ncbistdaa(c)).collect();
            let eff_sp = rps_effective_search_space(
                aa_ncaa.len(),
                rps_db.total_letters,
                rps_db.profiles.len(),
                &params,
            );
            let ungap_cutoff =
                rps_ungapped_cutoff(rps_db.scale_factor, &params, eff_sp, domain_inclusion_ethresh);
            let min_gap_score = rps_min_raw_score(
                domain_inclusion_ethresh,
                rps_db.scale_factor,
                params.lambda_gap,
                min_prof_k,
                eff_sp,
            );
            QueryUnit {
                aa_ncaa,
                eff_searchsp: eff_sp,
                ungap_cutoff,
                min_gap_score,
            }
        })
        .collect();

    // Stage 1A: Chunk-outer, query-inner tiled seeding + SIMD ungapped X-drop
    let triggers = seed_units_cpu(rps_db, lookup, &units, window_size, xdrop_ungap, num_threads);

    // Stage 1B: Parallel gapped X-drop + Schäffer (2001) comp-based stats + exact traceback
    let workers = num_threads.max(1).min(n);
    let slots: Vec<std::sync::Mutex<Vec<RpsDomainHit>>> =
        (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    let next_q = AtomicUsize::new(0);
    let max_prof_len = rps_db.profiles.iter().map(|p| p.len).max().unwrap_or(256);

    thread::scope(|s| {
        for _ in 0..workers {
            let units_ref = &units;
            let trigs_ref = &triggers;
            let slots_ref = &slots;
            let counter = &next_q;
            s.spawn(move || {
                let mut scratch = RpsGappedScratch::new(max_prof_len);
                let mut rescaled_buf: Vec<i32> = Vec::new();
                loop {
                    let qi = counter.fetch_add(1, AtomicOrd::Relaxed);
                    if qi >= n {
                        break;
                    }
                    let trigs = &trigs_ref[qi];
                    if trigs.is_empty() {
                        continue;
                    }
                    let u = &units_ref[qi];
                    let q_probs = query_composition_ncaa(&u.aa_ncaa);
                    let mut out_hits: Vec<RpsDomainHit> = Vec::new();

                    let mut idx = 0usize;
                    while idx < trigs.len() {
                        let pid = trigs[idx].prof_id as usize;
                        let mut end = idx + 1;
                        while end < trigs.len() && trigs[end].prof_id as usize == pid {
                            end += 1;
                        }
                        let prof = &rps_db.profiles[pid];
                        let prof_pssm = &rps_db.pssm[prof.col_offset * RPS_AA_SIZE
                            ..(prof.col_offset + prof.len) * RPS_AA_SIZE];

                        let mut found_boxes: Vec<(i32, i32, i32, i32)> = Vec::new();
                        let mut comp_ratio: Option<f64> = None;

                        for t in &trigs[idx..end] {
                            let q_mid = (t.q_start + t.q_end) / 2;
                            let s_mid = (t.s_start + t.s_end) / 2;
                            if found_boxes.iter().any(|&(qs, qe, ss, se)| {
                                q_mid >= qs && q_mid <= qe && s_mid >= ss && s_mid <= se
                            }) {
                                continue;
                            }

                            let (q_seed, s_seed) = best_seed_anchor(
                                &u.aa_ncaa,
                                prof_pssm,
                                t.q_start,
                                t.q_end,
                                t.s_start,
                            );

                            let fwd = rps_gapped_pssm_xdrop(
                                &u.aa_ncaa,
                                prof_pssm,
                                prof.len,
                                q_seed as usize,
                                s_seed as usize,
                                1,
                                gap_open_scaled,
                                gap_ext_scaled,
                                xdrop_gap,
                                &mut scratch,
                            );
                            let bwd = rps_gapped_pssm_xdrop(
                                &u.aa_ncaa,
                                prof_pssm,
                                prof.len,
                                q_seed as usize,
                                s_seed as usize,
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
                            let prelim_cutoff = (u.min_gap_score as f64 * 0.72) as i32;
                            if prelim_score < prelim_cutoff {
                                continue;
                            }

                            // Schäffer (2001) RPS composition-based rescaling (matches stock deltablast)
                            let ratio = *comp_ratio.get_or_insert_with(|| {
                                let r = rps_comp_scale_ratio(
                                    &q_probs,
                                    prof_pssm,
                                    prof.len,
                                    rps_db.scale_factor,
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
                            let active_pssm = if (ratio - 1.0).abs() > 1e-4 {
                                &rescaled_buf[..]
                            } else {
                                prof_pssm
                            };

                            let aln = rps_gapped_traceback(
                                &u.aa_ncaa,
                                active_pssm,
                                &prof.seq_stdaa,
                                prof.len,
                                q_seed as usize,
                                s_seed as usize,
                                gap_open_scaled,
                                gap_ext_scaled,
                                xdrop_gap_final,
                                want_aln_strings,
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

                            let (bits, ev) = rps_score_to_bits_evalue(
                                aln.score,
                                rps_db.scale_factor,
                                params.lambda_gap,
                                prof.karlin_k,
                                u.eff_searchsp,
                            );
                            if ev > domain_inclusion_ethresh {
                                continue;
                            }

                            out_hits.push(RpsDomainHit {
                                prof_id: pid,
                                raw_score: ((aln.score as f64) / rps_db.scale_factor).round()
                                    as i32,
                                bitscore: bits,
                                evalue: ev,
                                qstart: aln.q_start0 + 1,
                                qend: aln.q_end0 + 1,
                                sstart: aln.s_start0 + 1,
                                send: aln.s_end0 + 1,
                                length: aln.length,
                                identical: aln.identical,
                                positives: aln.positives,
                                mismatches: aln.mismatches,
                                gapopen: aln.gapopen,
                                gaps: aln.gaps,
                                aligned_pairs: aln.aligned_pairs,
                                qseq_aln: aln.qseq_aln,
                                mid_aln: aln.mid_aln,
                                sseq_aln: aln.sseq_aln,
                            });
                        }

                        idx = end;
                    }

                    // Deterministic sort: best E-value first, tie-break raw_score desc, prof_id asc
                    out_hits.sort_by(|a, b| {
                        a.evalue
                            .total_cmp(&b.evalue)
                            .then_with(|| b.raw_score.cmp(&a.raw_score))
                            .then_with(|| a.prof_id.cmp(&b.prof_id))
                            .then_with(|| a.qstart.cmp(&b.qstart))
                            .then_with(|| a.sstart.cmp(&b.sstart))
                    });
                    *slots_ref[qi].lock().unwrap() = out_hits;
                }
            });
        }
    });

    slots.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

fn seed_units_cpu(
    db: &RpsDb,
    lookup: &RpsLookupIndex,
    units: &[QueryUnit],
    window_size: i32,
    xdrop_ungap: i32,
    num_threads: usize,
) -> Vec<Vec<UngapTrigger>> {
    let n = units.len();
    let mut all_trigs: Vec<Vec<UngapTrigger>> = vec![Vec::new(); n];
    if n == 0 || lookup.chunks.is_empty() {
        return all_trigs;
    }

    const TILE_SIZE: usize = 64;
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
                let mut diag_ring = [-1i32; DIAG_RING_SIZE];
                let mut diag_large: Vec<i32> = Vec::new();
                let mut base_offset = 0i32;

                let mut b_qpos: Vec<i32> = Vec::with_capacity(64);
                let mut b_dbpos: Vec<i32> = Vec::with_capacity(64);
                let mut b_ps: Vec<i32> = Vec::with_capacity(64);
                let mut b_pe: Vec<i32> = Vec::with_capacity(64);
                let mut b_pid: Vec<u32> = Vec::with_capacity(64);
                let mut b_dslot: Vec<usize> = Vec::with_capacity(64);
                let mut b_out: Vec<RpsUngapResult> = Vec::with_capacity(64);
                let mut q_keys_tile: Vec<Vec<u16>> = Vec::with_capacity(TILE_SIZE);

                loop {
                    let ti = counter.fetch_add(1, AtomicOrd::Relaxed);
                    if ti >= n_tiles {
                        break;
                    }
                    let u_start = ti * TILE_SIZE;
                    let u_end = (u_start + TILE_SIZE).min(n);
                    let tlen = u_end - u_start;

                    q_keys_tile.clear();
                    for unit in units.iter().take(u_end).skip(u_start) {
                        let qseq = &unit.aa_ncaa;
                        if qseq.len() < 3 {
                            q_keys_tile.push(Vec::new());
                        } else {
                            let mut keys = Vec::with_capacity(qseq.len() - 2);
                            let mut a0 = (qseq[0] as u16) & 31;
                            let mut a1 = (qseq[1] as u16) & 31;
                            for &b in &qseq[2..] {
                                let a2 = (b as u16) & 31;
                                keys.push((a0 << 10) | (a1 << 5) | a2);
                                a0 = a1;
                                a1 = a2;
                            }
                            q_keys_tile.push(keys);
                        }
                    }

                    let mut local_trigs: Vec<Vec<UngapTrigger>> = vec![Vec::new(); tlen];
                    for chunk in &lookup.chunks {
                        if chunk.ring_safe && window_size <= 95 {
                            for li in 0..tlen {
                                let keys = &q_keys_tile[li];
                                if keys.is_empty() {
                                    continue;
                                }
                                let u = &units[u_start + li];
                                seed_one_chunk_ring(
                                    db,
                                    chunk,
                                    &u.aa_ncaa,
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
                            }
                        } else {
                            for li in 0..tlen {
                                let keys = &q_keys_tile[li];
                                if keys.is_empty() {
                                    continue;
                                }
                                let u = &units[u_start + li];
                                seed_one_chunk_large(
                                    db,
                                    chunk,
                                    &u.aa_ncaa,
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
                        trigs.sort_by(|a, b| {
                            a.prof_id
                                .cmp(&b.prof_id)
                                .then_with(|| b.score.cmp(&a.score))
                                .then_with(|| a.q_start.cmp(&b.q_start))
                                .then_with(|| a.s_start.cmp(&b.s_start))
                        });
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

#[allow(clippy::too_many_arguments)]
fn seed_one_chunk_ring(
    db: &RpsDb,
    chunk: &ChunkLookup,
    qseq: &[u8],
    q_keys: &[u16],
    ungap_cutoff: i32,
    window_size: i32,
    xdrop_ungap: i32,
    diag_ring: &mut [i32; DIAG_RING_SIZE],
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
    let ring_mask = DIAG_RING_SIZE - 1;
    let c_start = chunk.col_start as i32;
    if *base_offset > i32::MAX / 2 - qlen - 1024 {
        diag_ring.fill(-1);
        *base_offset = 0;
    }
    let base = *base_offset;
    *base_offset = base + qlen + window_size + 16;

    for (qi0, &key) in q_keys.iter().enumerate() {
        let qpos = (qi0 + 2) as i32;
        let q_virt = base + qpos;
        let start = chunk.offsets[key as usize] as usize;
        let end = chunk.offsets[key as usize + 1] as usize;
        if start == end {
            continue;
        }

        b_qpos.clear();
        b_dbpos.clear();
        b_ps.clear();
        b_pe.clear();
        b_pid.clear();
        b_dslot.clear();

        let hits_slice = &chunk.hits_local_u16[start..end];
        for &local_pos in hits_slice {
            let local_i = local_pos as i32;
            let dslot = ((local_i - qpos) as usize) & ring_mask;
            let prev = diag_ring[dslot];
            if prev < base {
                diag_ring[dslot] = q_virt;
                continue;
            }
            let diff = q_virt - prev;
            if diff <= 0 {
                continue;
            }
            if diff <= window_size && diff >= 3 {
                let db_pos = c_start + local_i;
                let pid = db.col_to_prof[db_pos as usize];
                let ps = db.prof_offsets[pid as usize] as i32;
                let pe = ps + db.profiles[pid as usize].len as i32;
                b_qpos.push(qpos);
                b_dbpos.push(db_pos);
                b_ps.push(ps);
                b_pe.push(pe);
                b_pid.push(pid);
                b_dslot.push(dslot);
            } else if diff > window_size {
                diag_ring[dslot] = q_virt;
            }
        }

        let nb = b_qpos.len();
        if nb == 0 {
            continue;
        }
        b_out.resize(nb, RpsUngapResult::default());
        rps_ungapped_xdrop_batch(qseq, &db.pssm, b_qpos, b_dbpos, b_ps, b_pe, xdrop_ungap, b_out);
        for k in 0..nb {
            let r = b_out[k];
            let ps = b_ps[k];
            let dslot = b_dslot[k];
            let new_last = base + r.q_end.max(qpos);
            if new_last > diag_ring[dslot] {
                diag_ring[dslot] = new_last;
            }
            if r.score >= ungap_cutoff && r.q_end >= r.q_start && r.s_end >= r.s_start {
                out_trigs.push(UngapTrigger {
                    prof_id: b_pid[k],
                    q_start: r.q_start,
                    q_end: r.q_end,
                    s_start: r.s_start - ps,
                    s_end: r.s_end - ps,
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
    ungap_cutoff: i32,
    window_size: i32,
    xdrop_ungap: i32,
    diag_buf: &mut Vec<i32>,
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
    let c_len = (chunk.col_end - chunk.col_start) as usize;
    let total_diags = c_len + qseq.len() + 4;
    if diag_buf.len() < total_diags {
        diag_buf.resize(total_diags, -1);
    } else {
        diag_buf[..total_diags].fill(-1);
    }

    for (qi0, &key) in q_keys.iter().enumerate() {
        let qpos = (qi0 + 2) as i32;
        let start = chunk.offsets[key as usize] as usize;
        let end = chunk.offsets[key as usize + 1] as usize;
        if start == end {
            continue;
        }

        b_qpos.clear();
        b_dbpos.clear();
        b_ps.clear();
        b_pe.clear();
        b_pid.clear();
        b_dslot.clear();

        for &db_pos_u in &chunk.hits[start..end] {
            let db_pos = db_pos_u as i32;
            let local_i = db_pos - chunk.col_start as i32;
            let dslot = (local_i - qpos + qlen) as usize;
            let prev = diag_buf[dslot];
            if prev < 0 {
                diag_buf[dslot] = qpos;
                continue;
            }
            let diff = qpos - prev;
            if diff <= 0 {
                continue;
            }
            if diff <= window_size && diff >= 3 {
                let pid = db.col_to_prof[db_pos as usize];
                let ps = db.prof_offsets[pid as usize] as i32;
                let pe = ps + db.profiles[pid as usize].len as i32;
                b_qpos.push(qpos);
                b_dbpos.push(db_pos);
                b_ps.push(ps);
                b_pe.push(pe);
                b_pid.push(pid);
                b_dslot.push(dslot);
            } else if diff > window_size {
                diag_buf[dslot] = qpos;
            }
        }

        let nb = b_qpos.len();
        if nb == 0 {
            continue;
        }
        b_out.resize(nb, RpsUngapResult::default());
        rps_ungapped_xdrop_batch(qseq, &db.pssm, b_qpos, b_dbpos, b_ps, b_pe, xdrop_ungap, b_out);
        for k in 0..nb {
            let r = b_out[k];
            let ps = b_ps[k];
            let dslot = b_dslot[k];
            let new_last = r.q_end.max(qpos);
            if new_last > diag_buf[dslot] {
                diag_buf[dslot] = new_last;
            }
            if r.score >= ungap_cutoff && r.q_end >= r.q_start && r.s_end >= r.s_start {
                out_trigs.push(UngapTrigger {
                    prof_id: b_pid[k],
                    q_start: r.q_start,
                    q_end: r.q_end,
                    s_start: r.s_start - ps,
                    s_end: r.s_end - ps,
                    score: r.score,
                });
            }
        }
    }
}

fn best_seed_anchor(
    qseq: &[u8],
    prof_pssm: &[i32],
    q_start: i32,
    q_end: i32,
    s_start: i32,
) -> (i32, i32) {
    let len = (q_end - q_start + 1).max(1);
    let mut best_val = i32::MIN;
    let mut best_k = len / 2;
    let mut acc = 0i32;
    let mut running_min = 0i32;
    for k in 0..len {
        let qi = (q_start + k) as usize;
        let si = (s_start + k) as usize;
        if qi < qseq.len() && (si + 1) * RPS_AA_SIZE <= prof_pssm.len() {
            acc += prof_pssm[si * RPS_AA_SIZE + qseq[qi] as usize];
        }
        if acc < running_min {
            running_min = acc;
        }
        if acc - running_min > best_val {
            best_val = acc - running_min;
            best_k = k;
        }
    }
    (q_start + best_k, s_start + best_k)
}

struct RpsTracebackOut {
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
    aligned_pairs: Vec<(usize, usize)>,
    qseq_aln: Vec<u8>,
    mid_aln: Vec<u8>,
    sseq_aln: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TbOp {
    Match,
    DelS, // gap in profile (query advances)
    DelQ, // gap in query (profile advances)
}

#[allow(clippy::too_many_arguments)]
fn rps_gapped_half_tb(
    qseq: &[u8],
    prof_pssm: &[i32],
    slen: usize,
    q_start: usize,
    s_start: usize,
    dir: i32,
    gap_open: i32,
    gap_extend: i32,
    xdrop: i32,
) -> (i32, usize, usize, Vec<TbOp>) {
    let max_i = if dir >= 0 {
        qseq.len() - q_start
    } else {
        q_start
    };
    let max_j = if dir >= 0 { slen - s_start } else { s_start };
    if max_i == 0 || max_j == 0 {
        return (0, 0, 0, Vec::new());
    }

    let gap_oe = gap_open + gap_extend;
    let mut best_score = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    // Banded traceback rows: each row stores (j_lo, j_hi, state_bytes)
    // state byte: bits 0..1 = H src (0=diag, 1=E/DelS, 2=F/DelQ); bit 2 = E_ext; bit 3 = F_ext
    let mut rows: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(max_i.min(256) + 1);
    let mut prev_h = vec![RPS_NEG_INF; max_j + 2];
    let mut curr_h = vec![RPS_NEG_INF; max_j + 2];
    let mut prev_e = vec![RPS_NEG_INF; max_j + 2];
    let mut curr_e = vec![RPS_NEG_INF; max_j + 2];

    prev_h[0] = 0;
    let mut j_lo = 0usize;
    let mut j_hi = 0usize;
    let mut row0_tb = vec![0u8];
    for (j, slot) in prev_h.iter_mut().enumerate().take(max_j + 1).skip(1) {
        let v = -(gap_open + gap_extend * j as i32);
        if v < -xdrop {
            break;
        }
        *slot = v;
        row0_tb.push(2 | if j > 1 { 8 } else { 0 });
        j_hi = j;
    }
    rows.push((0, j_hi, row0_tb));

    for i in 1..=max_i {
        let q_idx = if dir >= 0 {
            q_start + i - 1
        } else {
            q_start - i
        };
        let q_aa = qseq[q_idx] as usize;
        let mut next_j_lo = max_j + 1;
        let mut next_j_hi = 0usize;
        let mut any_ok = false;
        let mut f_val = RPS_NEG_INF;
        let mut f_ext_flag = false;

        let mut row_tb: Vec<u8> = Vec::with_capacity((j_hi - j_lo + 16).min(max_j + 1));
        let mut tb_j_lo = max_j + 1;

        let j_start = j_lo;
        let mut j = j_start;
        if j == 0 {
            let h0 = -(gap_open + gap_extend * i as i32);
            let thresh = best_score - xdrop;
            if h0 >= thresh {
                curr_h[0] = h0;
                curr_e[0] = h0;
                f_val = h0 - gap_oe;
                f_ext_flag = false;
                tb_j_lo = 0;
                row_tb.push(1 | if i > 1 { 4 } else { 0 });
                next_j_lo = 0;
                next_j_hi = 0;
                any_ok = true;
            } else {
                curr_h[0] = RPS_NEG_INF;
                curr_e[0] = RPS_NEG_INF;
            }
            j = 1;
        }

        let j_limit = (j_hi + 1).min(max_j);
        let mut thresh = best_score - xdrop;

        while j <= max_j {
            let h_diag = if j >= 1 && j > j_lo && j - 1 <= j_hi {
                prev_h[j - 1]
            } else {
                RPS_NEG_INF
            };
            let s_idx = if dir >= 0 {
                s_start + j - 1
            } else {
                s_start - j
            };
            let sub = prof_pssm[s_idx * RPS_AA_SIZE + q_aa];
            let h_m = if h_diag > RPS_NEG_INF / 2 {
                h_diag + sub
            } else {
                RPS_NEG_INF
            };

            let mut e_val = RPS_NEG_INF;
            let mut e_is_ext = false;
            if j >= j_lo && j <= j_hi {
                let e1 = if prev_e[j] > RPS_NEG_INF / 2 {
                    prev_e[j] - gap_extend
                } else {
                    RPS_NEG_INF
                };
                let e2 = if prev_h[j] > RPS_NEG_INF / 2 {
                    prev_h[j] - gap_oe
                } else {
                    RPS_NEG_INF
                };
                if e1 >= e2 && e1 > RPS_NEG_INF / 2 {
                    e_val = e1;
                    e_is_ext = true;
                } else {
                    e_val = e2;
                }
            }

            let mut h = h_m;
            let mut src = 0u8;
            if e_val > h {
                h = e_val;
                src = 1;
            }
            if f_val > h {
                h = f_val;
                src = 2;
            }

            let tb_byte = src | if e_is_ext { 4 } else { 0 } | if f_ext_flag { 8 } else { 0 };
            if tb_j_lo > j {
                if h >= thresh {
                    tb_j_lo = j;
                    row_tb.push(tb_byte);
                }
            } else {
                row_tb.push(tb_byte);
            }

            if h < thresh {
                curr_h[j] = RPS_NEG_INF;
                curr_e[j] = RPS_NEG_INF;
                if f_val > RPS_NEG_INF / 2 {
                    f_val -= gap_extend;
                    f_ext_flag = true;
                    if f_val < thresh {
                        f_val = RPS_NEG_INF;
                        f_ext_flag = false;
                    }
                }
                if j > j_limit && f_val == RPS_NEG_INF {
                    break;
                }
            } else {
                curr_h[j] = h;
                curr_e[j] = e_val;
                if h > best_score {
                    best_score = h;
                    best_i = i;
                    best_j = j;
                    thresh = best_score - xdrop;
                }
                let f_open = h - gap_oe;
                let f_ext = if f_val > RPS_NEG_INF / 2 {
                    f_val - gap_extend
                } else {
                    RPS_NEG_INF
                };
                if f_ext > f_open {
                    f_val = f_ext;
                    f_ext_flag = true;
                } else {
                    f_val = f_open;
                    f_ext_flag = false;
                }
                if j < next_j_lo {
                    next_j_lo = j;
                }
                next_j_hi = j;
                any_ok = true;
            }
            j += 1;
        }

        if !any_ok {
            break;
        }
        let tb_hi = tb_j_lo + row_tb.len() - 1;
        rows.push((tb_j_lo, tb_hi, row_tb));

        // Clear unused range before swap
        for k in j_lo..=j_hi {
            prev_h[k] = RPS_NEG_INF;
            prev_e[k] = RPS_NEG_INF;
        }
        std::mem::swap(&mut prev_h, &mut curr_h);
        std::mem::swap(&mut prev_e, &mut curr_e);
        j_lo = next_j_lo;
        j_hi = next_j_hi;
    }

    // Backtrack from (best_i, best_j) to (0, 0)
    let mut ops = Vec::with_capacity(best_i + best_j);
    let mut ci = best_i;
    let mut cj = best_j;
    let mut state = 0u8; // 0 = H, 1 = E (DelS), 2 = F (DelQ)
    while ci > 0 || cj > 0 {
        let (r_lo, _r_hi, ref tb) = rows[ci];
        let b = tb[cj - r_lo];
        if state == 0 {
            let src = b & 3;
            match src {
                0 => {
                    ops.push(TbOp::Match);
                    ci -= 1;
                    cj -= 1;
                }
                1 => {
                    ops.push(TbOp::DelS);
                    if (b & 4) != 0 {
                        state = 1;
                    }
                    ci -= 1;
                }
                _ => {
                    ops.push(TbOp::DelQ);
                    if (b & 8) != 0 {
                        state = 2;
                    }
                    cj -= 1;
                }
            }
        } else if state == 1 {
            ops.push(TbOp::DelS);
            if (b & 4) == 0 {
                state = 0;
            }
            ci -= 1;
        } else {
            ops.push(TbOp::DelQ);
            if (b & 8) == 0 {
                state = 0;
            }
            cj -= 1;
        }
    }

    if dir >= 0 {
        ops.reverse();
    }
    (best_score, best_i, best_j, ops)
}

#[allow(clippy::too_many_arguments)]
fn rps_gapped_traceback(
    qseq: &[u8],
    prof_pssm: &[i32],
    prof_seq: &[u8],
    slen: usize,
    q_seed: usize,
    s_seed: usize,
    gap_open: i32,
    gap_extend: i32,
    xdrop_final: i32,
    want_strings: bool,
) -> RpsTracebackOut {
    let (l_sc, l_q, l_s, l_ops) = rps_gapped_half_tb(
        qseq, prof_pssm, slen, q_seed, s_seed, -1, gap_open, gap_extend, xdrop_final,
    );
    let (r_sc, r_q, r_s, r_ops) = rps_gapped_half_tb(
        qseq, prof_pssm, slen, q_seed, s_seed, 1, gap_open, gap_extend, xdrop_final,
    );

    let total_len = l_ops.len() + r_ops.len();
    if total_len == 0 {
        return RpsTracebackOut {
            score: 0,
            q_start0: q_seed,
            q_end0: q_seed,
            s_start0: s_seed,
            s_end0: s_seed,
            length: 0,
            identical: 0,
            positives: 0,
            mismatches: 0,
            gapopen: 0,
            gaps: 0,
            aligned_pairs: Vec::new(),
            qseq_aln: Vec::new(),
            mid_aln: Vec::new(),
            sseq_aln: Vec::new(),
        };
    }

    let q_start0 = q_seed - l_q;
    let q_end0 = (q_seed + r_q).saturating_sub(1);
    let s_start0 = s_seed - l_s;
    let s_end0 = (s_seed + r_s).saturating_sub(1);

    let mut qi = q_start0;
    let mut si = s_start0;
    let mut identical = 0usize;
    let mut positives = 0usize;
    let mut mismatches = 0usize;
    let mut gapopen = 0usize;
    let mut gaps = 0usize;
    let mut prev_op = TbOp::Match;
    let mut aligned_pairs = Vec::with_capacity(total_len);
    let mut qseq_aln = if want_strings {
        Vec::with_capacity(total_len)
    } else {
        Vec::new()
    };
    let mut mid_aln = if want_strings {
        Vec::with_capacity(total_len)
    } else {
        Vec::new()
    };
    let mut sseq_aln = if want_strings {
        Vec::with_capacity(total_len)
    } else {
        Vec::new()
    };

    for &op in l_ops.iter().chain(r_ops.iter()) {
        match op {
            TbOp::Match => {
                let qa = qseq[qi];
                let sa = prof_seq.get(si).copied().unwrap_or(21);
                let sc = prof_pssm[si * RPS_AA_SIZE + qa as usize];
                aligned_pairs.push((qi, si));
                if qa == sa && is_std_ncaa(qa) {
                    identical += 1;
                    positives += 1;
                    if want_strings {
                        let ch = ncbistdaa_to_ascii(qa);
                        qseq_aln.push(ch);
                        mid_aln.push(ch);
                        sseq_aln.push(ch);
                    }
                } else {
                    mismatches += 1;
                    if sc > 0 {
                        positives += 1;
                    }
                    if want_strings {
                        qseq_aln.push(ncbistdaa_to_ascii(qa));
                        mid_aln.push(if sc > 0 { b'+' } else { b' ' });
                        sseq_aln.push(ncbistdaa_to_ascii(sa));
                    }
                }
                qi += 1;
                si += 1;
            }
            TbOp::DelS => {
                gaps += 1;
                if prev_op != TbOp::DelS {
                    gapopen += 1;
                }
                if want_strings {
                    qseq_aln.push(ncbistdaa_to_ascii(qseq[qi]));
                    mid_aln.push(b' ');
                    sseq_aln.push(b'-');
                }
                qi += 1;
            }
            TbOp::DelQ => {
                gaps += 1;
                if prev_op != TbOp::DelQ {
                    gapopen += 1;
                }
                if want_strings {
                    qseq_aln.push(b'-');
                    mid_aln.push(b' ');
                    sseq_aln.push(ncbistdaa_to_ascii(prof_seq.get(si).copied().unwrap_or(21)));
                }
                si += 1;
            }
        }
        prev_op = op;
    }

    RpsTracebackOut {
        score: l_sc + r_sc,
        q_start0,
        q_end0,
        s_start0,
        s_end0,
        length: total_len,
        identical,
        positives,
        mismatches,
        gapopen,
        gaps,
        aligned_pairs,
        qseq_aln,
        mid_aln,
        sseq_aln,
    }
}

fn rps_effective_search_space(
    query_len: usize,
    db_total_letters: u64,
    db_num_seqs: usize,
    params: &RpsKarlinParams,
) -> i64 {
    let m = query_len as f64;
    let n = db_total_letters as f64;
    let nseq = db_num_seqs.max(1) as f64;
    if m <= 0.0 || n <= 0.0 {
        return 1;
    }
    let alpha_d_lambda = params.a_gap / params.lambda_gap;
    let max_ell = ((m.min(n / nseq)) - 1.0).max(0.0);
    let mut lo = 0.0f64;
    let mut hi = max_ell;
    let mut ell = 0.0f64;
    for _ in 0..25 {
        let mid = 0.5 * (lo + hi);
        let eff_m = m - mid;
        let eff_n = n - nseq * mid;
        if eff_m <= 1.0 || eff_n <= 1.0 {
            hi = mid;
            continue;
        }
        let sp = params.k_gap * eff_m * eff_n;
        let f_mid = if sp > 1.0 {
            params.beta_gap + alpha_d_lambda * sp.ln() - mid
        } else {
            -mid
        };
        if f_mid > 0.0 {
            lo = mid;
            ell = mid;
        } else {
            hi = mid;
        }
    }
    let adj = (ell.floor() as i64).clamp(0, (query_len as i64).saturating_sub(1));
    let eff_q = (query_len as i64 - adj).max(1);
    let eff_db = (db_total_letters as i64 - (db_num_seqs.max(1) as i64) * adj).max(1);
    eff_q.saturating_mul(eff_db).max(1)
}

#[inline]
fn rps_score_to_bits_evalue(
    raw_score: i32,
    scale_factor: f64,
    lambda_gap: f64,
    prof_k: f64,
    eff_sp: i64,
) -> (f64, f64) {
    let k_eff = prof_k.max(1e-12);
    let s = (raw_score as f64) / scale_factor.max(1e-9);
    let bits = (lambda_gap * s - k_eff.ln()) / std::f64::consts::LN_2;
    let exp_arg = -lambda_gap * s;
    let ev = if exp_arg < -700.0 {
        0.0
    } else {
        let e = (eff_sp as f64) * k_eff * exp_arg.exp();
        if e < 1e-180 { 0.0 } else { e }
    };
    (bits, ev)
}

fn rps_min_raw_score(
    evalue_thresh: f64,
    scale_factor: f64,
    lambda_gap: f64,
    min_k: f64,
    eff_sp: i64,
) -> i32 {
    if evalue_thresh <= 0.0 {
        return i32::MAX / 4;
    }
    let ratio = (eff_sp as f64) * min_k.max(1e-12) / evalue_thresh;
    if ratio <= 1.0 {
        return 1;
    }
    let s_unscaled = ratio.ln() / lambda_gap;
    ((s_unscaled * scale_factor).floor() as i32).max(1)
}

fn rps_ungapped_cutoff(
    scale_factor: f64,
    params: &RpsKarlinParams,
    eff_sp: i64,
    evalue_thresh: f64,
) -> i32 {
    let gap_bits = if evalue_thresh > 0.0 {
        let ratio = (eff_sp as f64) * params.k_gap / evalue_thresh;
        if ratio > 1.0 {
            ratio.ln() / std::f64::consts::LN_2
        } else {
            10.0
        }
    } else {
        22.0
    };
    let trig_bits = (gap_bits - 3.0).clamp(11.0, 20.5);
    let raw = (trig_bits * std::f64::consts::LN_2 + params.k_ungap.ln()) / params.lambda_ungap;
    ((raw * scale_factor).floor() as i32).max((8.0 * scale_factor) as i32)
}

fn query_composition_ncaa(qseq: &[u8]) -> [f64; RPS_AA_SIZE] {
    let mut counts = [0u64; RPS_AA_SIZE];
    let mut total = 0u64;
    for &aa in qseq {
        if is_std_ncaa(aa) {
            counts[aa as usize] += 1;
            total += 1;
        }
    }
    if total < 10 {
        return STD_AA_PROBS_NCAA;
    }
    let inv = 1.0 / (total as f64);
    let mut probs = [0.0; RPS_AA_SIZE];
    for &a in &STD_AA_NCAA {
        probs[a as usize] = (counts[a as usize] as f64) * inv;
    }
    probs
}

fn rps_comp_scale_ratio(
    q_probs: &[f64; RPS_AA_SIZE],
    prof_pssm: &[i32],
    prof_len: usize,
    scale_factor: f64,
    lambda_ungap_std: f64,
) -> f64 {
    if prof_len == 0 {
        return 1.0;
    }
    let inv_len = 1.0 / (prof_len as f64);
    const HIST_OFF: i32 = 64;
    const HIST_LEN: usize = 129;
    let mut hist = [0.0f64; HIST_LEN];
    let mut expected = 0.0f64;
    let mut min_s = i32::MAX;
    let mut max_s = i32::MIN;
    let mut overflow = false;

    for c in 0..prof_len {
        let row = &prof_pssm[c * RPS_AA_SIZE..(c + 1) * RPS_AA_SIZE];
        for &a in &STD_AA_NCAA {
            let p = q_probs[a as usize];
            if p <= 0.0 {
                continue;
            }
            let s = row[a as usize];
            if s <= -30000 {
                continue;
            }
            min_s = min_s.min(s);
            max_s = max_s.max(s);
            let w = p * inv_len;
            expected += w * (s as f64);
            let idx = s + HIST_OFF;
            if (0..HIST_LEN as i32).contains(&idx) {
                hist[idx as usize] += w;
            } else {
                overflow = true;
            }
        }
    }
    if expected >= -1e-6 || max_s <= 0 {
        return 1.0;
    }

    let target_lam = lambda_ungap_std / scale_factor.max(1e-9);
    let mut lam = target_lam;
    if !overflow {
        let lo_i = (min_s + HIST_OFF).max(0) as usize;
        let hi_i = (max_s + HIST_OFF).min((HIST_LEN - 1) as i32) as usize;
        for _ in 0..25 {
            let mut f = -1.0f64;
            let mut df = 0.0f64;
            for (idx, &w) in hist.iter().enumerate().take(hi_i + 1).skip(lo_i) {
                if w == 0.0 {
                    continue;
                }
                let s = (idx as i32 - HIST_OFF) as f64;
                let term = w * (lam * s).exp();
                f += term;
                df += term * s;
            }
            if f.abs() < 1e-8 {
                break;
            }
            if df.abs() < 1e-12 || !df.is_finite() {
                return 1.0;
            }
            let next = lam - f / df;
            if next <= 1e-6 || !next.is_finite() {
                lam *= 0.5;
            } else {
                lam = next;
            }
        }
    } else {
        for _ in 0..25 {
            let mut f = -1.0f64;
            let mut df = 0.0f64;
            for c in 0..prof_len {
                let row = &prof_pssm[c * RPS_AA_SIZE..(c + 1) * RPS_AA_SIZE];
                for &a in &STD_AA_NCAA {
                    let p = q_probs[a as usize];
                    let s = row[a as usize];
                    if p <= 0.0 || s <= -30000 {
                        continue;
                    }
                    let sf = s as f64;
                    let term = p * inv_len * (lam * sf).exp();
                    f += term;
                    df += term * sf;
                }
            }
            if f.abs() < 1e-8 {
                break;
            }
            if df.abs() < 1e-12 || !df.is_finite() {
                return 1.0;
            }
            let next = lam - f / df;
            if next <= 1e-6 || !next.is_finite() {
                lam *= 0.5;
            } else {
                lam = next;
            }
        }
    }

    let ratio = lam / target_lam;
    if ratio.is_finite() {
        ratio.clamp(0.50, 1.08)
    } else {
        1.0
    }
}

pub fn sort_domain_hits_for_display(hits: &mut [RpsDomainHit]) {
    hits.sort_by(|a, b| {
        a.evalue
            .total_cmp(&b.evalue)
            .then_with(|| b.raw_score.cmp(&a.raw_score))
            .then_with(|| a.prof_id.cmp(&b.prof_id))
            .then_with(|| a.qstart.cmp(&b.qstart))
            .then_with(|| Ordering::Equal)
    });
}
