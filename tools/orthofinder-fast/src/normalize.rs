//! Parallel OrthoFinder-style gene-length bitscore normalization, Reciprocal Best Hit
//! (RBH) thresholding, and deterministic symmetric orthogroup graph construction.
//!
//! Reference: Emms & Kelly (2015), Genome Biology 16:157.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::thread;

use crate::fasta::{resolve_seq_id, ProteomeIndex};

#[derive(Debug, Clone, Copy)]
pub struct DirectedHit {
    pub query: u32,
    pub target: u32,
    pub bitscore: f64,
}

#[derive(Debug, Clone)]
pub struct NormParams {
    pub threads: usize,
    pub evalue_max: f64,
    pub min_rbh_for_fit: usize,
    pub top_bin_fraction: f64,
    pub num_bins: usize,
    pub score_floor: f64,
}

impl Default for NormParams {
    fn default() -> Self {
        Self {
            threads: 1,
            evalue_max: 1e-3,
            min_rbh_for_fit: 20,
            top_bin_fraction: 0.05,
            num_bins: 100,
            score_floor: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FitResult {
    pub species_q: u32,
    pub species_t: u32,
    pub slope: f64,
    pub intercept: f64,
    pub rbh_count: usize,
    pub rbh_cutoff: f64,
    pub used_regression: bool,
}

#[derive(Debug, Clone)]
pub struct GraphBuildResult {
    pub edges: Vec<(u32, u32, f64)>,
    pub raw_hits_kept: usize,
    pub raw_hits_total: usize,
    pub pair_fits: Vec<FitResult>,
}

/// Parse BLAST/DIAMOND `outfmt 6` tabular hits and retain the best bitscore per
/// `(query, target)` pair passing `evalue_max`.
pub fn parse_outfmt6_hits(
    path: &Path,
    index: &ProteomeIndex,
    evalue_max: f64,
) -> io::Result<(Vec<DirectedHit>, usize)> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1 << 16, file);
    let mut best: HashMap<(u32, u32), f64> = HashMap::new();
    let mut line = String::new();
    let mut total = 0usize;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let mut cols = s.split('\t');
        let (Some(q_tok), Some(t_tok)) = (cols.next(), cols.next()) else {
            continue;
        };
        // Standard outfmt 6: qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore
        let evalue_str = cols.nth(8);
        let bitscore_str = cols.next();
        let (Some(ev_s), Some(bs_s)) = (evalue_str, bitscore_str) else {
            continue;
        };
        let Ok(evalue) = ev_s.parse::<f64>() else {
            continue;
        };
        let Ok(bitscore) = bs_s.parse::<f64>() else {
            continue;
        };
        if !evalue.is_finite() || !bitscore.is_finite() || evalue > evalue_max || bitscore <= 0.0 {
            continue;
        }
        let (Some(q), Some(t)) = (resolve_seq_id(index, q_tok), resolve_seq_id(index, t_tok)) else {
            continue;
        };
        total += 1;
        let entry = best.entry((q, t)).or_insert(bitscore);
        if bitscore > *entry {
            *entry = bitscore;
        }
    }

    let mut hits: Vec<DirectedHit> = best
        .into_iter()
        .map(|((query, target), bitscore)| DirectedHit {
            query,
            target,
            bitscore,
        })
        .collect();
    hits.sort_unstable_by_key(|h| (h.query, h.target));
    Ok((hits, total))
}

/// Pure-Rust deterministic k-mer similarity search (explicit `-S builtin` fallback
/// when no external `diamond-fast` / `diamond` is installed).
pub fn builtin_kmer_search(
    index: &ProteomeIndex,
    k: usize,
    min_shared_kmers: usize,
    evalue_out_path: &Path,
) -> io::Result<Vec<DirectedHit>> {
    use std::collections::HashSet;
    let k = k.max(3);
    let mut seq_kmers: Vec<Vec<u64>> = vec![Vec::new(); index.sequences.len()];
    let mut inv_index: HashMap<u64, Vec<u32>> = HashMap::new();

    for sp in &index.species {
        let file = File::open(&sp.path)?;
        let reader = BufReader::with_capacity(1 << 16, file);
        let mut current_gid: Option<u32> = None;
        let mut current_seq = Vec::<u8>::new();

        let flush = |gid: Option<u32>,
                     seq: &mut Vec<u8>,
                     seq_kmers: &mut [Vec<u64>],
                     inv_index: &mut HashMap<u64, Vec<u32>>| {
            if let Some(id) = gid {
                if seq.len() >= k {
                    let mut set = HashSet::<u64>::with_capacity(seq.len());
                    for w in seq.windows(k) {
                        let mut h: u64 = 0xcbf29ce484222325;
                        for &b in w {
                            h ^= b.to_ascii_uppercase() as u64;
                            h = h.wrapping_mul(0x100000001b3);
                        }
                        set.insert(h);
                    }
                    let mut list: Vec<u64> = set.into_iter().collect();
                    list.sort_unstable();
                    for &h in &list {
                        inv_index.entry(h).or_default().push(id);
                    }
                    seq_kmers[id as usize] = list;
                }
            }
            seq.clear();
        };

        for line in reader.lines() {
            let line = line?;
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if let Some(rest) = t.strip_prefix('>') {
                flush(current_gid.take(), &mut current_seq, &mut seq_kmers, &mut inv_index);
                if let Some(tok) = rest.split_whitespace().next() {
                    current_gid = index.header_to_global.get(tok).copied();
                }
            } else {
                current_seq.extend(t.bytes().filter(|b| b.is_ascii_alphabetic()));
            }
        }
        flush(current_gid.take(), &mut current_seq, &mut seq_kmers, &mut inv_index);
    }

    let mut hits = Vec::new();
    let mut writer = BufWriter::new(File::create(evalue_out_path)?);
    let mut counts: HashMap<u32, usize> = HashMap::new();

    for (q, kmers) in seq_kmers.iter().enumerate() {
        counts.clear();
        for &h in kmers {
            if let Some(targets) = inv_index.get(&h) {
                for &t in targets {
                    *counts.entry(t).or_insert(0) += 1;
                }
            }
        }
        let qlen = index.sequences[q].length as f64;
        let mut q_hits: Vec<(u32, usize)> = counts
            .iter()
            .filter_map(|(&t, &c)| if c >= min_shared_kmers { Some((t, c)) } else { None })
            .collect();
        q_hits.sort_unstable_by_key(|&(t, _)| t);

        for (t, shared) in q_hits {
            let tlen = index.sequences[t as usize].length as f64;
            let qk = seq_kmers[q].len().max(1) as f64;
            let tk = seq_kmers[t as usize].len().max(1) as f64;
            let union = (qk + tk - shared as f64).max(1.0);
            let jaccard = shared as f64 / union;
            let bitscore = 20.0 + 4.0 * (shared as f64) * (1.0 + jaccard) * (qlen * tlen).sqrt() / qlen.max(tlen).max(1.0);
            let pident = (100.0 * jaccard).min(100.0);
            let evalue = (10.0f64).powf(-0.15 * bitscore).max(1e-180);
            writeln!(
                writer,
                "{}\t{}\t{:.2}\t{}\t0\t0\t1\t{}\t1\t{}\t{:.3e}\t{:.2}",
                index.sequences[q].ortho_id,
                index.sequences[t as usize].ortho_id,
                pident,
                shared,
                index.sequences[q].length,
                index.sequences[t as usize].length,
                evalue,
                bitscore,
            )?;
            hits.push(DirectedHit {
                query: q as u32,
                target: t,
                bitscore,
            });
        }
    }
    writer.flush()?;
    Ok(hits)
}

type PairNormResult = (FitResult, Vec<(u32, u32, f64)>);

/// Normalize all-vs-all directed hits into a deterministic symmetric orthogroup graph.
///
/// Parallelizes species-pair normalization across `params.threads` using `std::thread::scope`
/// and merges results in canonical `(u, v)` sorted order so output is byte-identical across
/// thread counts.
pub fn build_normalized_graph(
    index: &ProteomeIndex,
    hits: &[DirectedHit],
    params: &NormParams,
) -> GraphBuildResult {
    let n_species = index.species.len();
    let lengths: Vec<f64> = index.sequences.iter().map(|s| s.length.max(1) as f64).collect();
    let seq_species: Vec<u32> = index.sequences.iter().map(|s| s.species_id).collect();

    // Partition hits by directed species pair (sq, st).
    let mut pair_buckets: Vec<Vec<DirectedHit>> = vec![Vec::new(); n_species * n_species];
    for &h in hits {
        let sq = seq_species[h.query as usize] as usize;
        let st = seq_species[h.target as usize] as usize;
        pair_buckets[sq * n_species + st].push(h);
    }

    // Collect non-self species pairs (sq, st) with sq != st.
    let mut pairs = Vec::with_capacity(n_species * n_species);
    for sq in 0..n_species {
        for st in 0..n_species {
            if sq != st {
                pairs.push((sq as u32, st as u32));
            }
        }
    }

    let threads = params.threads.max(1).min(pairs.len().max(1));
    let mut pair_results: Vec<PairNormResult> = Vec::with_capacity(pairs.len());

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        let chunk_size = pairs.len().div_ceil(threads).max(1);
        for chunk in pairs.chunks(chunk_size) {
            let buckets_ref = &pair_buckets;
            let lengths_ref = &lengths;
            let params_ref = params;
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for &(sq, st) in chunk {
                    let forward = &buckets_ref[sq as usize * n_species + st as usize];
                    let reverse = &buckets_ref[st as usize * n_species + sq as usize];
                    let (fit, edges) =
                        normalize_species_pair(sq, st, forward, reverse, lengths_ref, params_ref);
                    local.push((fit, edges));
                }
                local
            }));
        }
        for handle in handles {
            pair_results.extend(handle.join().expect("normalize worker panicked"));
        }
    });

    // Sort pair fits canonically for deterministic reporting.
    let mut pair_fits: Vec<FitResult> = pair_results.iter().map(|(f, _)| *f).collect();
    pair_fits.sort_unstable_by_key(|f| (f.species_q, f.species_t));

    // Track each gene's best normalized inter-species hit score for self-hit thresholding.
    let mut best_nonself = vec![0.0f64; index.sequences.len()];
    let mut directed_kept: Vec<(u32, u32, f64)> = Vec::new();
    for (_, edges) in pair_results {
        for (q, t, score) in edges {
            if score > best_nonself[q as usize] {
                best_nonself[q as usize] = score;
            }
            directed_kept.push((q, t, score));
        }
    }

    // Handle self-species pairs (sq == st): keep paralog hits scoring >= best non-self hit.
    for sp in 0..n_species {
        let self_hits = &pair_buckets[sp * n_species + sp];
        if self_hits.is_empty() {
            continue;
        }
        let fit = fit_length_bias(
            sp as u32,
            sp as u32,
            self_hits,
            &lengths,
            params,
        );
        for h in self_hits {
            if h.query == h.target {
                continue;
            }
            let s_norm = apply_norm(h.bitscore, lengths[h.query as usize], lengths[h.target as usize], &fit);
            let thresh = best_nonself[h.query as usize].max(params.score_floor);
            if s_norm >= thresh && s_norm > 0.0 {
                directed_kept.push((h.query, h.target, s_norm));
            }
        }
        pair_fits.push(fit);
    }
    pair_fits.sort_unstable_by_key(|f| (f.species_q, f.species_t));

    let raw_hits_kept = directed_kept.len();

    // Symmetrize into canonical undirected edges (min(u,v), max(u,v)) taking the max weight
    // across directions (deterministic regardless of input/thread ordering).
    let mut sym: HashMap<(u32, u32), f64> = HashMap::with_capacity(directed_kept.len());
    for (u, v, w) in directed_kept {
        if u == v || w <= 0.0 || !w.is_finite() {
            continue;
        }
        let key = if u < v { (u, v) } else { (v, u) };
        let entry = sym.entry(key).or_insert(w);
        if w > *entry {
            *entry = w;
        }
    }

    let mut edges: Vec<(u32, u32, f64)> = sym
        .into_iter()
        .map(|((u, v), w)| (u, v, w))
        .collect();
    edges.sort_unstable_by_key(|&(u, v, _)| (u, v));

    GraphBuildResult {
        edges,
        raw_hits_kept,
        raw_hits_total: hits.len(),
        pair_fits,
    }
}

fn normalize_species_pair(
    sq: u32,
    st: u32,
    forward: &[DirectedHit],
    reverse: &[DirectedHit],
    lengths: &[f64],
    params: &NormParams,
) -> (FitResult, Vec<(u32, u32, f64)>) {
    if forward.is_empty() {
        return (
            FitResult {
                species_q: sq,
                species_t: st,
                slope: 0.0,
                intercept: 0.0,
                rbh_count: 0,
                rbh_cutoff: params.score_floor,
                used_regression: false,
            },
            Vec::new(),
        );
    }

    let best_fwd = best_hits_by_query(forward);
    let best_rev = best_hits_by_query(reverse);

    let mut rbh_hits = Vec::new();
    for (&q, &(t, bs)) in &best_fwd {
        if let Some(&(back_q, _)) = best_rev.get(&t) {
            if back_q == q {
                rbh_hits.push(DirectedHit {
                    query: q,
                    target: t,
                    bitscore: bs,
                });
            }
        }
    }
    rbh_hits.sort_unstable_by_key(|h| (h.query, h.target));

    let sample = if rbh_hits.len() >= params.min_rbh_for_fit {
        &rbh_hits
    } else {
        forward
    };
    let mut fit = fit_length_bias(sq, st, sample, lengths, params);
    fit.rbh_count = rbh_hits.len();

    let mut rbh_cutoff = params.score_floor;
    if !rbh_hits.is_empty() {
        let mut min_rbh_norm = f64::INFINITY;
        for h in &rbh_hits {
            let s = apply_norm(h.bitscore, lengths[h.query as usize], lengths[h.target as usize], &fit);
            if s < min_rbh_norm {
                min_rbh_norm = s;
            }
        }
        if min_rbh_norm.is_finite() {
            rbh_cutoff = min_rbh_norm.max(params.score_floor);
        }
    }
    fit.rbh_cutoff = rbh_cutoff;

    let mut kept = Vec::new();
    for h in forward {
        let s = apply_norm(h.bitscore, lengths[h.query as usize], lengths[h.target as usize], &fit);
        if s >= rbh_cutoff && s > 0.0 {
            kept.push((h.query, h.target, s));
        }
    }
    (fit, kept)
}

fn best_hits_by_query(hits: &[DirectedHit]) -> HashMap<u32, (u32, f64)> {
    let mut best: HashMap<u32, (u32, f64)> = HashMap::new();
    for h in hits {
        best.entry(h.query)
            .and_modify(|cur| {
                if h.bitscore > cur.1 || (h.bitscore == cur.1 && h.target < cur.0) {
                    *cur = (h.target, h.bitscore);
                }
            })
            .or_insert((h.target, h.bitscore));
    }
    best
}

fn fit_length_bias(
    sq: u32,
    st: u32,
    sample: &[DirectedHit],
    lengths: &[f64],
    params: &NormParams,
) -> FitResult {
    if sample.len() < params.min_rbh_for_fit {
        return FitResult {
            species_q: sq,
            species_t: st,
            slope: 0.0,
            intercept: 0.0,
            rbh_count: 0,
            rbh_cutoff: params.score_floor,
            used_regression: false,
        };
    }

    let mut pts: Vec<(f64, f64)> = sample
        .iter()
        .filter_map(|h| {
            let prod = lengths[h.query as usize] * lengths[h.target as usize];
            if prod > 0.0 && h.bitscore > 0.0 {
                Some((prod.log10(), h.bitscore.log10()))
            } else {
                None
            }
        })
        .collect();
    if pts.len() < params.min_rbh_for_fit {
        return FitResult {
            species_q: sq,
            species_t: st,
            slope: 0.0,
            intercept: 0.0,
            rbh_count: 0,
            rbh_cutoff: params.score_floor,
            used_regression: false,
        };
    }

    // Sort by log10(L_q * L_t) and take top-scoring envelope per bin (Emms & Kelly 2015).
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    let n_bins = params.num_bins.min(pts.len() / 2).max(1);
    let bin_size = pts.len().div_ceil(n_bins);
    let mut env = Vec::with_capacity(pts.len());
    for chunk in pts.chunks(bin_size) {
        let mut sorted = chunk.to_vec();
        sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let take = ((sorted.len() as f64) * params.top_bin_fraction).ceil() as usize;
        let take = take.clamp(1, sorted.len());
        env.extend_from_slice(&sorted[..take]);
    }

    let n = env.len() as f64;
    let sum_x: f64 = env.iter().map(|&(x, _)| x).sum();
    let sum_y: f64 = env.iter().map(|&(_, y)| y).sum();
    let mean_x = sum_x / n;
    let mean_y = sum_y / n;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for &(x, y) in &env {
        let dx = x - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }

    if den <= 1e-12 {
        return FitResult {
            species_q: sq,
            species_t: st,
            slope: 0.0,
            intercept: mean_y,
            rbh_count: 0,
            rbh_cutoff: params.score_floor,
            used_regression: false,
        };
    }

    let slope = (num / den).clamp(-1.0, 2.0);
    let intercept = mean_y - slope * mean_x;
    FitResult {
        species_q: sq,
        species_t: st,
        slope,
        intercept,
        rbh_count: 0,
        rbh_cutoff: params.score_floor,
        used_regression: true,
    }
}

#[inline]
fn apply_norm(bitscore: f64, lq: f64, lt: f64, fit: &FitResult) -> f64 {
    if !fit.used_regression {
        return bitscore;
    }
    let expected = 10.0f64.powf(fit.intercept + fit.slope * (lq * lt).log10());
    if expected > 0.0 && expected.is_finite() {
        bitscore / expected
    } else {
        bitscore
    }
}

pub fn write_abc_graph(
    index: &ProteomeIndex,
    edges: &[(u32, u32, f64)],
    path: &Path,
) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for &(u, v, weight) in edges {
        writeln!(
            w,
            "{}\t{}\t{:.6}",
            index.sequences[u as usize].ortho_id,
            index.sequences[v as usize].ortho_id,
            weight
        )?;
    }
    w.flush()
}
