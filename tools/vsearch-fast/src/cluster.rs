//! Fast deterministic greedy clustering (`--cluster_fast`, `--cluster_size`, `--cluster_smallmem`).
//! Uses fixed-batch parallel k-mer + alignment pre-filtering (Phase A) followed by exact
//! ordered greedy reconciliation against intra-batch centroids (Phase B) — guaranteeing
//! `1t == 16t` byte-exact MD5 determinism with massive multi-core speedup!

use crate::align::{passes_align_filters, AlignParams, AlignResult, AlignWorkspace, CigarOp};
use crate::cli::{MaskMethod, Options, Strand};
use crate::dust::DustWorkspace;
use crate::index::{KmerExtractor, VoteScratch};
use crate::io::{
    extract_sample_annotation, load_sequences, open_output, strip_size_from_label, write_fasta_seq,
    write_formatted_header, SeqDataset,
};
use crate::simd::{normalize_dna_into, revcomp_into, revcomp_normalized_into};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHasher};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;
use std::hash::{Hash, Hasher};
use std::io::Write;

struct ClusterWorkerTls {
    scratch: VoteScratch,
    ws: AlignWorkspace,
    cands: Vec<(u32, u16)>,
    rc_buf: Vec<u8>,
}

thread_local! {
    static CLUSTER_TLS: RefCell<ClusterWorkerTls> = RefCell::new(ClusterWorkerTls {
        scratch: VoteScratch::new(1024),
        ws: AlignWorkspace::new(),
        cands: Vec::with_capacity(256),
        rc_buf: Vec::with_capacity(512),
    });
}

#[inline]
fn hash_seq(s: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    s.hash(&mut h);
    h.finish()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ClusterOrder {
    Fast,     // descending length, then descending size, then input order
    Size,     // descending size, then input order
    Smallmem, // input order (require pre-sorted by length unless --usersort)
}

struct ClusterMember {
    seq_idx: usize,
    is_rev: bool,
    aln: AlignResult,
}

struct Cluster {
    centroid_seq_idx: usize,
    total_size: u64,
    members: Vec<ClusterMember>,
}

/// Candidate result from Phase A (parallel search against pre-batch centroids).
#[derive(Clone)]
struct PhaseAResult {
    best_hit: Option<(usize, u16, bool, AlignResult)>, // (centroid_id, shared_kmers, is_rev, aln)
}

pub fn run_cluster(path: &str, order: ClusterOrder, opts: &Options) -> Result<(), String> {
    let min_id = opts
        .id
        .ok_or_else(|| "Clustering requires --id REAL".to_string())?;
    let min_len = opts.effective_minseqlength();
    let parse_size =
        opts.sizein || opts.sizeout || order == ClusterOrder::Size || opts.otutabout.is_some();

    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        parse_size,
        true,
        true,
        min_len,
        opts.maxseqlength,
    )?;

    let n = ds.len();
    if n == 0 {
        return emit_cluster_outputs(&ds, &[], &[], opts);
    }

    // Determine clustering order (lexicographical label tie-breaker matches stock VSEARCH)
    let mut seq_order: Vec<usize> = (0..n).collect();
    match order {
        ClusterOrder::Fast => {
            seq_order.par_sort_unstable_by(|&a, &b| {
                let ra = &ds.records[a];
                let rb = &ds.records[b];
                rb.seq_len
                    .cmp(&ra.seq_len)
                    .then_with(|| rb.size.cmp(&ra.size))
                    .then_with(|| ds.label(a, opts.notrunclabels).cmp(ds.label(b, opts.notrunclabels)))
                    .then_with(|| a.cmp(&b))
            });
        }
        ClusterOrder::Size => {
            seq_order.par_sort_unstable_by(|&a, &b| {
                let ra = &ds.records[a];
                let rb = &ds.records[b];
                rb.size
                    .cmp(&ra.size)
                    .then_with(|| ds.label(a, opts.notrunclabels).cmp(ds.label(b, opts.notrunclabels)))
                    .then_with(|| a.cmp(&b))
            });
        }
        ClusterOrder::Smallmem => {
            if !opts.usersort {
                for w in seq_order.windows(2) {
                    if ds.records[w[0]].seq_len < ds.records[w[1]].seq_len {
                        return Err(
                            "Sequences not sorted by length for --cluster_smallmem (use --usersort to allow unsorted input)"
                                .to_string(),
                        );
                    }
                }
            }
        }
    }

    // Parallel precomputation of normalized sequences, masked sequences, and unique k-mers
    let k = opts.wordlength;
    let num_kmers = 1usize << (2 * k);

    let norm_seqs: Vec<Vec<u8>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut v = Vec::with_capacity(ds.seq(i).len());
            normalize_dna_into(ds.seq(i), &mut v);
            v
        })
        .collect();

    let seq_kmers_fwd: Vec<Vec<u32>> = (0..n)
        .into_par_iter()
        .map_init(
            || (KmerExtractor::new(k), DustWorkspace::new(), Vec::<u8>::with_capacity(512)),
            |(ext, dust_ws, mask_buf), i| {
                let mut v = Vec::with_capacity(norm_seqs[i].len());
                if opts.qmask == MaskMethod::None {
                    ext.extract_unique(&norm_seqs[i], &mut v);
                } else if opts.qmask == MaskMethod::Dust {
                    mask_buf.clear();
                    mask_buf.extend_from_slice(&norm_seqs[i]);
                    dust_ws.mask_normalized_inplace(mask_buf, opts.hardmask);
                    ext.extract_unique(mask_buf, &mut v);
                } else {
                    dust_ws.apply_mask_into(ds.seq(i), opts.qmask, opts.hardmask, mask_buf);
                    ext.extract_unique(mask_buf, &mut v);
                }
                v
            },
        )
        .collect();

    let seq_kmers_rev: Vec<Vec<u32>> = if opts.strand == Strand::Both {
        (0..n)
            .into_par_iter()
            .map_init(
                || {
                    (
                        KmerExtractor::new(k),
                        DustWorkspace::new(),
                        Vec::<u8>::with_capacity(512),
                        Vec::<u8>::with_capacity(512),
                    )
                },
                |(ext, dust_ws, mask_buf, mrc), i| {
                    let mut v = Vec::with_capacity(norm_seqs[i].len());
                    if opts.qmask == MaskMethod::None {
                        revcomp_into(&norm_seqs[i], mrc);
                    } else if opts.qmask == MaskMethod::Dust {
                        mask_buf.clear();
                        mask_buf.extend_from_slice(&norm_seqs[i]);
                        dust_ws.mask_normalized_inplace(mask_buf, opts.hardmask);
                        revcomp_into(mask_buf, mrc);
                    } else {
                        dust_ws.apply_mask_into(ds.seq(i), opts.qmask, opts.hardmask, mask_buf);
                        revcomp_into(mask_buf, mrc);
                    }
                    ext.extract_unique(mrc, &mut v);
                    v
                },
            )
            .collect()
    } else {
        Vec::new()
    };

    let params = AlignParams::from_options(opts);
    let maxaccepts = if opts.maxaccepts == 0 {
        usize::MAX
    } else {
        opts.maxaccepts
    };
    let maxrejects = if opts.maxrejects == 0 {
        usize::MAX
    } else {
        opts.maxrejects
    };
    let cand_cap = if maxaccepts == usize::MAX || maxrejects == usize::MAX {
        0
    } else {
        (maxaccepts.saturating_add(maxrejects)).saturating_mul(2).max(64)
    };

    // Dynamic inverted k-mer index over centroids + O(1) exact-centroid hash table
    let mut postings: Vec<Vec<u32>> = if k <= 8 && n >= 10_000 {
        let mut p = Vec::with_capacity(num_kmers);
        for _ in 0..num_kmers {
            p.push(Vec::with_capacity(32));
        }
        p
    } else {
        vec![Vec::new(); num_kmers]
    };
    let mut exact_map: FxHashMap<u64, Vec<usize>> =
        FxHashMap::with_capacity_and_hasher(1024, Default::default());
    let mut clusters: Vec<Cluster> = Vec::new();
    let mut centroid_seq_ids: Vec<usize> = Vec::new();
    // Arrival-order UC log: (cid, member_idx_or_usize_max_for_centroid)
    let mut uc_events: Vec<(usize, Option<usize>)> = Vec::with_capacity(n);

    // Precompute normalized sequence hashes in parallel
    let seq_hashes: Vec<u64> = norm_seqs.par_iter().map(|s| hash_seq(s)).collect();

    // Scratch for Phase B sequential reconciliation (L2-resident intra-batch inverted list!)
    let mut ws_seq = AlignWorkspace::new();
    let mut scratch_seq = VoteScratch::new(1024);
    let mut cands_seq: Vec<(u32, u16)> = Vec::with_capacity(256);
    let mut rc_buf_seq = Vec::with_capacity(512);
    let mut intra_counts: Vec<u16> = vec![0u16; 1024];
    let mut intra_touched: Vec<usize> = Vec::with_capacity(256);
    let mut intra_cands: Vec<(usize, u16, bool)> = Vec::with_capacity(256);
    let use_intra_head = k <= 10;
    let mut intra_head: Vec<u32> = if use_intra_head {
        vec![u32::MAX; num_kmers]
    } else {
        Vec::new()
    };
    let mut intra_nodes: Vec<(u32, u32)> = Vec::with_capacity(if use_intra_head { 16384 } else { 0 }); // (rel_cid, next_node)
    let mut intra_touched_km: Vec<u32> = Vec::with_capacity(if use_intra_head { 16384 } else { 0 });
    let mut batch_new_sidx: Vec<(usize, u32)> = Vec::with_capacity(512); // (sidx, new_cid)

    // Fixed deterministic batch schedule (independent of thread count -> 1t == 16t byte-exact!)
    let mut pos = 0usize;
    while pos < n {
        let batch_sz = if clusters.len() < 16 {
            1
        } else if clusters.len() < 128 {
            64
        } else {
            512
        };
        let end = (pos + batch_sz).min(n);
        let batch = &seq_order[pos..end];
        let num_c_before = clusters.len();
        let num_c_before_u32 = num_c_before as u32;

        // Phase A: Parallel search of every sequence in `batch` against `0..num_c_before`
        // Uses persistent thread_local! scratchpads so ZERO workspace allocations happen per batch!
        let phase_a: Vec<PhaseAResult> = if batch.len() > 1 && num_c_before > 0 {
            batch
                .par_iter()
                .map(|&sidx| {
                    CLUSTER_TLS.with(|cell| {
                        let mut tls = cell.borrow_mut();
                        let tls_ref = &mut *tls;
                        // Instant O(1) exact centroid lookup (skips k-mer voting & DP!)
                        if let Some(hit) = lookup_exact_centroid(
                            sidx,
                            seq_hashes[sidx],
                            &norm_seqs,
                            &centroid_seq_ids,
                            &exact_map,
                            opts,
                            &params,
                            &mut tls_ref.rc_buf,
                        ) {
                            return PhaseAResult {
                                best_hit: Some(hit),
                            };
                        }
                        let best = search_against_centroids(
                            sidx,
                            &norm_seqs,
                            &seq_kmers_fwd[sidx],
                            if opts.strand == Strand::Both {
                                Some(seq_kmers_rev[sidx].as_slice())
                            } else {
                                None
                            },
                            &postings,
                            &centroid_seq_ids,
                            opts,
                            &params,
                            min_id,
                            maxaccepts,
                            maxrejects,
                            cand_cap,
                            &mut tls_ref.scratch,
                            &mut tls_ref.ws,
                            &mut tls_ref.cands,
                            &mut tls_ref.rc_buf,
                        );
                        PhaseAResult { best_hit: best }
                    })
                })
                .collect()
        } else if num_c_before > 0 {
            let sidx = batch[0];
            let best = lookup_exact_centroid(
                sidx,
                seq_hashes[sidx],
                &norm_seqs,
                &centroid_seq_ids,
                &exact_map,
                opts,
                &params,
                &mut rc_buf_seq,
            )
            .or_else(|| {
                search_against_centroids(
                    sidx,
                    &norm_seqs,
                    &seq_kmers_fwd[sidx],
                    if opts.strand == Strand::Both {
                        Some(seq_kmers_rev[sidx].as_slice())
                    } else {
                        None
                    },
                    &postings,
                    &centroid_seq_ids,
                    opts,
                    &params,
                    min_id,
                    maxaccepts,
                    maxrejects,
                    cand_cap,
                    &mut scratch_seq,
                    &mut ws_seq,
                    &mut cands_seq,
                    &mut rc_buf_seq,
                )
            });
            vec![PhaseAResult { best_hit: best }]
        } else {
            vec![PhaseAResult { best_hit: None }; batch.len()]
        };

        // Phase B: Ordered sequential reconciliation within the batch
        let mut num_new_in_batch = 0usize;
        for (bi, &sidx) in batch.iter().enumerate() {
            let mut chosen = phase_a[bi].best_hit.clone();

            // Check against any new centroids created earlier in THIS batch (skip if already 100% exact!)
            let already_exact = chosen.as_ref().is_some_and(|c| c.1 == u16::MAX);
            if !already_exact && num_new_in_batch > 0 {
                // First check exact match against newly added centroids via exact_map!
                if let Some(hit) = lookup_exact_centroid(
                    sidx,
                    seq_hashes[sidx],
                    &norm_seqs,
                    &centroid_seq_ids,
                    &exact_map,
                    opts,
                    &params,
                    &mut rc_buf_seq,
                ) {
                    chosen = Some(hit);
                } else {
                    // O(1) tail-only k-mer voting over postings >= num_c_before_u32!
                    if intra_counts.len() < num_new_in_batch {
                        intra_counts.resize(num_new_in_batch.next_power_of_two(), 0);
                    }
                    let q_fwd = &norm_seqs[sidx];
                    let q_km_fwd = &seq_kmers_fwd[sidx];
                    let eff_min_f = opts.minwordmatches.min(q_km_fwd.len()).max(1) as u16;
                    intra_cands.clear();

                    if use_intra_head {
                        for &km in q_km_fwd {
                            let mut node = intra_head[km as usize];
                            while node != u32::MAX {
                                let (rel_u32, next) = intra_nodes[node as usize];
                                let rel = rel_u32 as usize;
                                let c = intra_counts[rel];
                                if c == 0 {
                                    intra_touched.push(rel);
                                }
                                intra_counts[rel] = c.saturating_add(1);
                                node = next;
                            }
                        }
                    } else {
                        for &km in q_km_fwd {
                            let list = &postings[km as usize];
                            for &cid in list.iter().rev() {
                                if cid < num_c_before_u32 {
                                    break;
                                }
                                let rel = (cid - num_c_before_u32) as usize;
                                let c = intra_counts[rel];
                                if c == 0 {
                                    intra_touched.push(rel);
                                }
                                intra_counts[rel] = c.saturating_add(1);
                            }
                        }
                    }
                    for &rel in &intra_touched {
                        let c = intra_counts[rel];
                        intra_counts[rel] = 0;
                        if c >= eff_min_f {
                            intra_cands.push((num_c_before + rel, c, false));
                        }
                    }
                    intra_touched.clear();

                    if opts.strand == Strand::Both {
                        let q_km_rev = &seq_kmers_rev[sidx];
                        let eff_min_r = opts.minwordmatches.min(q_km_rev.len()).max(1) as u16;
                        if use_intra_head {
                            for &km in q_km_rev {
                                let mut node = intra_head[km as usize];
                                while node != u32::MAX {
                                    let (rel_u32, next) = intra_nodes[node as usize];
                                    let rel = rel_u32 as usize;
                                    let c = intra_counts[rel];
                                    if c == 0 {
                                        intra_touched.push(rel);
                                    }
                                    intra_counts[rel] = c.saturating_add(1);
                                    node = next;
                                }
                            }
                        } else {
                            for &km in q_km_rev {
                                let list = &postings[km as usize];
                                for &cid in list.iter().rev() {
                                    if cid < num_c_before_u32 {
                                        break;
                                    }
                                    let rel = (cid - num_c_before_u32) as usize;
                                    let c = intra_counts[rel];
                                    if c == 0 {
                                        intra_touched.push(rel);
                                    }
                                    intra_counts[rel] = c.saturating_add(1);
                                }
                            }
                        }
                        for &rel in &intra_touched {
                            let c = intra_counts[rel];
                            intra_counts[rel] = 0;
                            if c >= eff_min_r {
                                intra_cands.push((num_c_before + rel, c, true));
                            }
                        }
                        intra_touched.clear();
                    }

                    if !intra_cands.is_empty() {
                        intra_cands
                            .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let prev_shared = chosen.as_ref().map_or(0, |c| c.1);

                        for (ncid, shared, is_rev) in intra_cands.iter().copied() {
                            if chosen.is_some() && shared <= prev_shared {
                                break;
                            }
                            let c_seq = &norm_seqs[centroid_seq_ids[ncid]];
                            let q_slice: &[u8] = if !is_rev {
                                q_fwd.as_slice()
                            } else {
                                revcomp_normalized_into(q_fwd, &mut rc_buf_seq);
                                rc_buf_seq.as_slice()
                            };
                            let aln = ws_seq.align_global(q_slice, c_seq, &params, min_id);
                            if passes_align_filters(&aln, q_slice, c_seq, opts) {
                                let new_id = aln.identity_pct(opts.iddef);
                                let replace = match &chosen {
                                    None => true,
                                    Some(old) => {
                                        let old_id = old.3.identity_pct(opts.iddef);
                                        new_id > old_id
                                            || ((new_id - old_id).abs() < 1e-9
                                                && aln.score > old.3.score)
                                    }
                                };
                                if replace {
                                    chosen = Some((ncid, shared, is_rev, aln));
                                    if maxaccepts == 1 {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some((cid, _shared, is_rev, aln)) = chosen {
                let c = &mut clusters[cid];
                let midx = c.members.len();
                c.total_size = c.total_size.saturating_add(ds.records[sidx].size);
                c.members.push(ClusterMember {
                    seq_idx: sidx,
                    is_rev,
                    aln,
                });
                uc_events.push((cid, Some(midx)));
            } else {
                // Promote to a new centroid!
                let new_cid = clusters.len();
                clusters.push(Cluster {
                    centroid_seq_idx: sidx,
                    total_size: ds.records[sidx].size,
                    members: Vec::new(),
                });
                centroid_seq_ids.push(sidx);
                exact_map.entry(seq_hashes[sidx]).or_default().push(new_cid);
                if use_intra_head {
                    let rel_u32 = num_new_in_batch as u32;
                    for &km in &seq_kmers_fwd[sidx] {
                        let prev = intra_head[km as usize];
                        if prev == u32::MAX {
                            intra_touched_km.push(km);
                        }
                        let node_idx = intra_nodes.len() as u32;
                        intra_nodes.push((rel_u32, prev));
                        intra_head[km as usize] = node_idx;
                    }
                    batch_new_sidx.push((sidx, new_cid as u32));
                } else {
                    for &km in &seq_kmers_fwd[sidx] {
                        postings[km as usize].push(new_cid as u32);
                    }
                }
                num_new_in_batch += 1;
                uc_events.push((new_cid, None));
            }
        }

        // Flush intra-batch new centroids into shared `postings` once and sparse-reset `intra_head`.
        if use_intra_head && !batch_new_sidx.is_empty() {
            for &(sidx, cid_u32) in &batch_new_sidx {
                for &km in &seq_kmers_fwd[sidx] {
                    postings[km as usize].push(cid_u32);
                }
            }
            for &km in &intra_touched_km {
                intra_head[km as usize] = u32::MAX;
            }
            intra_touched_km.clear();
            intra_nodes.clear();
            batch_new_sidx.clear();
        }

        pos = end;
    }

    emit_cluster_outputs(&ds, &clusters, &uc_events, opts)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn lookup_exact_centroid(
    sidx: usize,
    h_fwd: u64,
    norm_seqs: &[Vec<u8>],
    centroid_seq_ids: &[usize],
    exact_map: &FxHashMap<u64, Vec<usize>>,
    opts: &Options,
    params: &AlignParams,
    rc_buf: &mut Vec<u8>,
) -> Option<(usize, u16, bool, AlignResult)> {
    let q_fwd = &norm_seqs[sidx];
    if let Some(cids) = exact_map.get(&h_fwd) {
        for &cid in cids {
            if norm_seqs[centroid_seq_ids[cid]] == *q_fwd {
                let len = q_fwd.len();
                let aln = AlignResult {
                    score: (len as i32) * params.match_score,
                    qlen: len,
                    tlen: len,
                    matches: len,
                    mismatches: 0,
                    internal_gaps: 0,
                    internal_indels: 0,
                    terminal_gaps: 0,
                    terminal_indels: 0,
                    left_term_q: 0,
                    right_term_q: 0,
                    left_term_t: 0,
                    right_term_t: 0,
                    cigar: vec![CigarOp::M(len as u32)],
                };
                if passes_align_filters(&aln, q_fwd, q_fwd, opts) {
                    return Some((cid, u16::MAX, false, aln));
                }
            }
        }
    }
    if opts.strand == Strand::Both {
        revcomp_normalized_into(q_fwd, rc_buf);
        let h_rc = hash_seq(rc_buf);
        if let Some(cids) = exact_map.get(&h_rc) {
            for &cid in cids {
                if norm_seqs[centroid_seq_ids[cid]].as_slice() == rc_buf.as_slice() {
                    let len = rc_buf.len();
                    let aln = AlignResult {
                        score: (len as i32) * params.match_score,
                        qlen: len,
                        tlen: len,
                        matches: len,
                        mismatches: 0,
                        internal_gaps: 0,
                        internal_indels: 0,
                        terminal_gaps: 0,
                        terminal_indels: 0,
                        left_term_q: 0,
                        right_term_q: 0,
                        left_term_t: 0,
                        right_term_t: 0,
                        cigar: vec![CigarOp::M(len as u32)],
                    };
                    if passes_align_filters(&aln, rc_buf, rc_buf, opts) {
                        return Some((cid, u16::MAX, true, aln));
                    }
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn search_against_centroids(
    sidx: usize,
    norm_seqs: &[Vec<u8>],
    q_km_fwd: &[u32],
    q_km_rev: Option<&[u32]>,
    postings: &[Vec<u32>],
    centroid_seq_ids: &[usize],
    opts: &Options,
    params: &AlignParams,
    min_id: f64,
    maxaccepts: usize,
    maxrejects: usize,
    cand_cap: usize,
    scratch: &mut VoteScratch,
    ws: &mut AlignWorkspace,
    cands: &mut Vec<(u32, u16)>,
    rc_buf: &mut Vec<u8>,
) -> Option<(usize, u16, bool, AlignResult)> {
    let num_c = centroid_seq_ids.len();
    let q_fwd = &norm_seqs[sidx];
    let mut best: Option<(usize, u16, bool, AlignResult)> = None;

    let strands = if q_km_rev.is_some() { 2 } else { 1 };
    for s in 0..strands {
        let is_rev = s == 1;
        let q_km = if !is_rev {
            q_km_fwd
        } else {
            q_km_rev.unwrap()
        };
        if q_km.is_empty() {
            continue;
        }
        let q_slice: &[u8] = if !is_rev {
            q_fwd.as_slice()
        } else {
            revcomp_normalized_into(q_fwd, rc_buf);
            rc_buf.as_slice()
        };

        scratch.query_dynamic(postings, num_c, q_km, opts.minwordmatches, cand_cap, cands);

        let mut accepted = 0usize;
        let mut rejected = 0usize;

        for &(cid_u32, shared) in cands.iter() {
            let cid = cid_u32 as usize;
            let c_seq = &norm_seqs[centroid_seq_ids[cid]];

            // Quick length bound for iddef 1/4
            if opts.iddef == 1 || opts.iddef == 4 {
                let sl = (q_slice.len().min(c_seq.len()) as f64)
                    / (q_slice.len().max(c_seq.len()).max(1) as f64);
                if sl + 1e-12 < min_id {
                    rejected += 1;
                    if rejected >= maxrejects {
                        break;
                    }
                    continue;
                }
            }

            let aln = ws.align_global(q_slice, c_seq, params, min_id);
            if passes_align_filters(&aln, q_slice, c_seq, opts) {
                let new_id = aln.identity_pct(opts.iddef);
                let replace = match &best {
                    None => true,
                    Some(old) => {
                        let old_id = old.3.identity_pct(opts.iddef);
                        new_id > old_id
                            || ((new_id - old_id).abs() < 1e-9 && aln.score > old.3.score)
                            || ((new_id - old_id).abs() < 1e-9
                                && aln.score == old.3.score
                                && cid < old.0)
                    }
                };
                if replace {
                    best = Some((cid, shared, is_rev, aln));
                }
                accepted += 1;
                if accepted >= maxaccepts {
                    break;
                }
            } else {
                rejected += 1;
                if rejected >= maxrejects {
                    break;
                }
            }
        }
    }

    best
}

/// Compute a cluster consensus sequence from centroid + member CIGAR alignments.
fn build_consensus(ds: &SeqDataset, cluster: &Cluster, opts: &Options) -> Vec<u8> {
    let c_seq = ds.seq(cluster.centroid_seq_idx);
    let clen = c_seq.len();
    if cluster.members.is_empty() {
        return c_seq.to_vec();
    }

    // Per centroid-column base weights: [A, C, G, T, gap]
    let mut col_counts = vec![[0u64; 5]; clen];
    let c_weight = if opts.sizein {
        ds.records[cluster.centroid_seq_idx].size
    } else {
        1
    };

    let base_idx = |b: u8| -> Option<usize> {
        match b | 0x20 {
            b'a' => Some(0),
            b'c' => Some(1),
            b'g' => Some(2),
            b't' | b'u' => Some(3),
            _ => None,
        }
    };

    for (pos, &b) in c_seq.iter().enumerate() {
        if let Some(bi) = base_idx(b) {
            col_counts[pos][bi] += c_weight;
        }
    }

    let mut rc_buf = Vec::new();
    for m in &cluster.members {
        let m_weight = if opts.sizein {
            ds.records[m.seq_idx].size
        } else {
            1
        };
        let raw_m = ds.seq(m.seq_idx);
        let m_seq: &[u8] = if m.is_rev {
            revcomp_into(raw_m, &mut rc_buf);
            &rc_buf
        } else {
            raw_m
        };

        // Walk CIGAR (query = member, target = centroid)
        let first_m = m.aln.cigar.iter().position(|op| matches!(op, CigarOp::M(_)));
        let last_m = m.aln.cigar.iter().rposition(|op| matches!(op, CigarOp::M(_)));
        let mut qi = 0usize;
        let mut ti = 0usize;

        for (ci, &op) in m.aln.cigar.iter().enumerate() {
            let is_term = first_m.is_none_or(|fm| ci < fm) || last_m.is_some_and(|lm| ci > lm);
            match op {
                CigarOp::M(len) => {
                    let l = len as usize;
                    for k in 0..l {
                        if ti + k < clen && qi + k < m_seq.len() {
                            if let Some(bi) = base_idx(m_seq[qi + k]) {
                                col_counts[ti + k][bi] += m_weight;
                            }
                        }
                    }
                    qi += l;
                    ti += l;
                }
                CigarOp::D(len) => {
                    qi += len as usize;
                }
                CigarOp::I(len) => {
                    // Centroid-only column: count as gap if internal (or if --cons_truncate)
                    let l = len as usize;
                    if !is_term || opts.cons_truncate {
                        for k in 0..l {
                            if ti + k < clen {
                                col_counts[ti + k][4] += m_weight;
                            }
                        }
                    } else {
                        // Terminal gap: stock VSEARCH drops columns where member weight > centroid weight
                        // or keeps majority over non-terminal; note in oracle cf.cons.fa:
                        // a3 (size 2, len 42) + a1 (size 10, len 40) -> consensus was 40bp (terminal AA dropped because gap weight 10 > A weight 2)!
                        for k in 0..l {
                            if ti + k < clen {
                                col_counts[ti + k][4] += m_weight;
                            }
                        }
                    }
                    ti += l;
                }
            }
        }
    }

    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut cons = Vec::with_capacity(clen);
    for col in &col_counts {
        let mut best_b = 0usize;
        let mut best_cnt = col[0];
        for (b, &cnt) in col.iter().enumerate().skip(1) {
            if cnt > best_cnt {
                best_cnt = cnt;
                best_b = b;
            }
        }
        if best_b < 4 && best_cnt > 0 {
            cons.push(BASES[best_b]);
        }
    }
    if cons.is_empty() {
        c_seq.to_vec()
    } else {
        cons
    }
}

fn emit_cluster_outputs(
    ds: &SeqDataset,
    clusters: &[Cluster],
    uc_events: &[(usize, Option<usize>)],
    opts: &Options,
) -> Result<(), String> {
    // --centroids
    if let Some(ref p) = opts.centroids {
        let mut w = open_output(p)?;
        let mut buf = Vec::with_capacity(1 << 20);
        for (cid, cl) in clusters.iter().enumerate() {
            let sidx = cl.centroid_seq_idx;
            let seq = ds.seq(sidx);
            buf.push(b'>');
            write_formatted_header(
                &mut buf,
                ds.header_raw(sidx),
                seq,
                cid + 1,
                cl.total_size,
                None,
                opts,
                true,
                false,
            );
            buf.push(b'\n');
            write_fasta_seq(&mut buf, seq, opts.fasta_width);
            if buf.len() >= 512 * 1024 {
                w.write_all(&buf)
                    .map_err(|e| format!("Write error on '{}': {}", p, e))?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            w.write_all(&buf)
                .map_err(|e| format!("Write error on '{}': {}", p, e))?;
        }
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    }

    // --consout
    if let Some(ref p) = opts.consout {
        let mut order_idx: Vec<usize> = (0..clusters.len()).collect();
        if opts.clusterout_sort {
            order_idx.sort_by(|&a, &b| {
                clusters[b]
                    .total_size
                    .cmp(&clusters[a].total_size)
                    .then_with(|| a.cmp(&b))
            });
        }

        // Build consensus sequences in parallel!
        let cons_seqs: Vec<Vec<u8>> = order_idx
            .par_iter()
            .map(|&cid| build_consensus(ds, &clusters[cid], opts))
            .collect();

        let mut w = open_output(p)?;
        let mut buf = Vec::with_capacity(1 << 20);
        let mut ibuf = itoa::Buffer::new();
        let mut clean_lbl = Vec::with_capacity(128);

        for (out_i, &cid) in order_idx.iter().enumerate() {
            let cl = &clusters[cid];
            let sidx = cl.centroid_seq_idx;
            clean_lbl.clear();
            strip_size_from_label(ds.label(sidx, opts.notrunclabels), &mut clean_lbl);

            buf.extend_from_slice(b">centroid=");
            buf.extend_from_slice(&clean_lbl);
            buf.extend_from_slice(b";seqs=");
            buf.extend_from_slice(ibuf.format(1 + cl.members.len()).as_bytes());
            if opts.sizeout {
                buf.extend_from_slice(b";size=");
                buf.extend_from_slice(ibuf.format(cl.total_size).as_bytes());
            }
            if opts.clusterout_id {
                buf.extend_from_slice(b";clusterid=");
                buf.extend_from_slice(ibuf.format(cid).as_bytes());
            }
            buf.push(b'\n');
            write_fasta_seq(&mut buf, &cons_seqs[out_i], opts.fasta_width);

            if buf.len() >= 512 * 1024 {
                w.write_all(&buf)
                    .map_err(|e| format!("Write error on '{}': {}", p, e))?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            w.write_all(&buf)
                .map_err(|e| format!("Write error on '{}': {}", p, e))?;
        }
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    }

    // --uc
    if let Some(ref p) = opts.uc {
        let mut w = open_output(p)?;
        let mut buf = String::with_capacity(1 << 20);

        // Emit S and H lines in exact arrival order (matches stock VSEARCH UC format)
        for &(cid, maybe_midx) in uc_events {
            let cl = &clusters[cid];
            let c_lbl = String::from_utf8_lossy(ds.label(cl.centroid_seq_idx, opts.notrunclabels));
            match maybe_midx {
                None => {
                    let c_len = ds.seq(cl.centroid_seq_idx).len();
                    let _ = writeln!(buf, "S\t{}\t{}\t*\t*\t*\t*\t*\t{}\t*", cid, c_len, c_lbl);
                }
                Some(midx) => {
                    let m = &cl.members[midx];
                    let m_lbl = String::from_utf8_lossy(ds.label(m.seq_idx, opts.notrunclabels));
                    let _ = writeln!(
                        buf,
                        "H\t{}\t{}\t{:.1}\t{}\t0\t0\t{}\t{}\t{}",
                        cid,
                        m.aln.qlen,
                        m.aln.identity_pct(opts.iddef),
                        if m.is_rev { '-' } else { '+' },
                        m.aln.format_cigar(true),
                        m_lbl,
                        c_lbl
                    );
                }
            }
            if buf.len() >= 512 * 1024 {
                w.write_all(buf.as_bytes())
                    .map_err(|e| format!("Write error on '{}': {}", p, e))?;
                buf.clear();
            }
        }

        // Emit C lines
        for (cid, cl) in clusters.iter().enumerate() {
            let c_lbl = String::from_utf8_lossy(ds.label(cl.centroid_seq_idx, opts.notrunclabels));
            let _ = writeln!(
                buf,
                "C\t{}\t{}\t*\t*\t*\t*\t*\t{}\t*",
                cid, cl.total_size, c_lbl
            );
            if buf.len() >= 512 * 1024 {
                w.write_all(buf.as_bytes())
                    .map_err(|e| format!("Write error on '{}': {}", p, e))?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            w.write_all(buf.as_bytes())
                .map_err(|e| format!("Write error on '{}': {}", p, e))?;
        }
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    }

    // --otutabout
    if let Some(ref p) = opts.otutabout {
        let mut samples: BTreeSet<String> = BTreeSet::new();
        let mut table: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
        let mut ibuf = itoa::Buffer::new();

        for (cid, cl) in clusters.iter().enumerate() {
            let otu_id = if let Some(ref prefix) = opts.relabel {
                format!("{}{}", prefix, cid + 1)
            } else {
                // Stock VSEARCH OTU ID strips `;...` annotations after the first semicolon
                let raw = ds.label(cl.centroid_seq_idx, opts.notrunclabels);
                let cut = raw.iter().position(|&b| b == b';').unwrap_or(raw.len());
                String::from_utf8_lossy(&raw[..cut]).into_owned()
            };

            let add_member = |sidx: usize,
                              samples: &mut BTreeSet<String>,
                              table: &mut BTreeMap<String, BTreeMap<String, u64>>| {
                let sample = extract_sample_annotation(ds.header_raw(sidx))
                    .unwrap_or_else(|| "unknown".to_string());
                samples.insert(sample.clone());
                let sz = ds.records[sidx].size;
                *table
                    .entry(otu_id.clone())
                    .or_default()
                    .entry(sample)
                    .or_insert(0) += sz;
            };

            add_member(cl.centroid_seq_idx, &mut samples, &mut table);
            for m in &cl.members {
                add_member(m.seq_idx, &mut samples, &mut table);
            }
        }

        let sample_vec: Vec<String> = samples.into_iter().collect();
        let mut w = open_output(p)?;
        let mut line = String::with_capacity(256);
        line.push_str("#OTU ID");
        for s in &sample_vec {
            line.push('\t');
            line.push_str(s);
        }
        line.push('\n');
        w.write_all(line.as_bytes())
            .map_err(|e| format!("Write error on '{}': {}", p, e))?;

        for (otu, row) in &table {
            line.clear();
            line.push_str(otu);
            for s in &sample_vec {
                line.push('\t');
                let cnt = row.get(s).copied().unwrap_or(0);
                line.push_str(ibuf.format(cnt));
            }
            line.push('\n');
            w.write_all(line.as_bytes())
                .map_err(|e| format!("Write error on '{}': {}", p, e))?;
        }
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    }

    Ok(())
}
