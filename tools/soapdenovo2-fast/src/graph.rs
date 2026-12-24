use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::kmer::{bit_to_base, canonical_u64, kmer_mask, revcomp_seq, revcomp_u64, FlatEdgeMap};

#[derive(Debug, Clone)]
pub struct Contig {
    pub id: usize,
    pub seq: Vec<u8>,
    pub cov: f64,
}

#[inline]
fn next_kmer_edge(v: u64, b: u64, mask_e: u64) -> u64 {
    ((v << 2) | b) & mask_e
}

#[inline]
fn prev_kmer_edge(v: u64, b: u64, k: usize) -> u64 {
    (b << (2 * k)) | v
}

#[inline]
fn out_neighbors(v: u64, k: usize, map: &FlatEdgeMap, mask_e: u64) -> ([u64; 4], usize) {
    let mut out = [0u64; 4];
    let mut n = 0usize;
    let _ = k;
    for b in 0u64..4 {
        let de = next_kmer_edge(v, b, mask_e);
        let ce = canonical_u64(de, k + 1);
        if map.get(ce).is_some() {
            out[n] = de;
            n += 1;
        }
    }
    (out, n)
}

#[inline]
fn in_neighbors(v: u64, k: usize, map: &FlatEdgeMap) -> ([u64; 4], usize) {
    let mut out = [0u64; 4];
    let mut n = 0usize;
    for b in 0u64..4 {
        let de = prev_kmer_edge(v, b, k);
        let ce = canonical_u64(de, k + 1);
        if map.get(ce).is_some() {
            out[n] = de;
            n += 1;
        }
    }
    (out, n)
}

fn push_kmer_bases(out: &mut Vec<u8>, kmer: u64, k: usize) {
    for i in (0..k).rev() {
        out.push(bit_to_base((kmer >> (2 * i)) & 3));
    }
}

/// Compact maximal non-branching paths of the canonical (k+1)-mer de Bruijn graph
/// into deterministically oriented unitigs.
pub fn compact_unitigs(edges: &[(u64, u32)], k: usize) -> Vec<Contig> {
    if edges.is_empty() {
        return Vec::new();
    }
    let mut map = FlatEdgeMap::from_sorted_slice(edges);
    compact_unitigs_with_map(edges, &mut map, k)
}

fn compact_unitigs_with_map(edges: &[(u64, u32)], map: &mut FlatEdgeMap, k: usize) -> Vec<Contig> {
    if edges.is_empty() {
        return Vec::new();
    }
    let mask_k = kmer_mask(k);
    let mask_e = kmer_mask(k + 1);

    let mut unitigs: Vec<Contig> = Vec::new();

    for &(ce, _) in edges {
        let Some(ce_cov) = map.mark_visited(ce) else {
            continue;
        };
        // Check if this canonical edge starts inside a non-branching path;
        // walk backward in the directed orientation `de = ce` first.
        let mut back_edges: Vec<u64> = Vec::new();
        let cur_e = ce;
        let mut sum_cov: u64 = ce_cov as u64;
        let mut n_edges: u64 = 1;

        let mut start_v = cur_e >> 2;
        loop {
            let (_out_n, out_d) = out_neighbors(start_v, k, map, mask_e);
            if out_d != 1 {
                break;
            }
            let (in_n, in_d) = in_neighbors(start_v, k, map);
            if in_d != 1 {
                break;
            }
            let pe = in_n[0];
            let pce = canonical_u64(pe, k + 1);
            let Some(pcov) = map.mark_visited(pce) else {
                break;
            };
            sum_cov += pcov as u64;
            n_edges += 1;
            back_edges.push(pe);
            start_v = pe >> 2;
        }

        // Now walk forward from `ce & mask_k`.
        let mut fwd_edges: Vec<u64> = Vec::new();
        let mut end_v = ce & mask_k;
        loop {
            let (_in_n, in_d) = in_neighbors(end_v, k, map);
            if in_d != 1 {
                break;
            }
            let (out_n, out_d) = out_neighbors(end_v, k, map, mask_e);
            if out_d != 1 {
                break;
            }
            let ne = out_n[0];
            let nce = canonical_u64(ne, k + 1);
            let Some(ncov) = map.mark_visited(nce) else {
                break;
            };
            sum_cov += ncov as u64;
            n_edges += 1;
            fwd_edges.push(ne);
            end_v = ne & mask_k;
        }

        // Reconstruct sequence: start_v (k bases) + last base of each edge in order.
        let total_len = k + back_edges.len() + 1 + fwd_edges.len();
        let mut seq = Vec::with_capacity(total_len);
        push_kmer_bases(&mut seq, start_v, k);
        for &e in back_edges.iter().rev() {
            seq.push(bit_to_base(e & 3));
        }
        seq.push(bit_to_base(ce & 3));
        for &e in &fwd_edges {
            seq.push(bit_to_base(e & 3));
        }

        let rc = revcomp_seq(&seq);
        let canon_seq = if rc < seq { rc } else { seq };
        let cov = sum_cov as f64 / n_edges as f64;
        unitigs.push(Contig {
            id: 0,
            seq: canon_seq,
            cov,
        });
    }

    map.clear_visited_all();
    unitigs.sort_unstable_by(|a, b| b.seq.len().cmp(&a.seq.len()).then_with(|| a.seq.cmp(&b.seq)));
    for (i, c) in unitigs.iter_mut().enumerate() {
        c.id = i + 1;
    }
    unitigs
}

#[inline]
fn unitig_endpoints_u64(seq: &[u8], k: usize) -> Option<(u64, u64)> {
    if seq.len() < k + 1 {
        return None;
    }
    let mut start = 0u64;
    for &b in &seq[..k] {
        let v = crate::kmer::base_to_2bit(b)?;
        start = (start << 2) | v;
    }
    let mut end = 0u64;
    for &b in &seq[seq.len() - k..] {
        let v = crate::kmer::base_to_2bit(b)?;
        end = (end << 2) | v;
    }
    Some((start, end))
}

fn collect_edges_from_unitigs(
    unitigs: &[Contig],
    k: usize,
    orig_map: &FlatEdgeMap,
) -> Vec<(u64, u32)> {
    let mut map = FlatEdgeMap::with_capacity(
        unitigs
            .iter()
            .map(|u| u.seq.len().saturating_sub(k))
            .sum::<usize>()
            .max(64),
    );
    let mask_e = kmer_mask(k + 1);
    let edge_len = k + 1;
    for u in unitigs {
        if u.seq.len() < edge_len {
            continue;
        }
        let mut fwd = 0u64;
        let mut run = 0usize;
        for &b in &u.seq {
            if let Some(v) = crate::kmer::base_to_2bit(b) {
                fwd = ((fwd << 2) | v) & mask_e;
                run += 1;
                if run >= edge_len {
                    let ce = canonical_u64(fwd, edge_len);
                    let cov = orig_map.get(ce).unwrap_or(1);
                    map.insert(ce, cov);
                }
            } else {
                fwd = 0;
                run = 0;
            }
        }
    }
    map.into_sorted_vec(1)
}

/// Deterministic graph simplification:
/// 1) Low-coverage edge filtering (cov <= edge_cov_cutoff)
/// 2) Iterative tip clipping + bubble merging + re-compaction
pub fn simplify_and_assemble(
    raw_edges: &[(u64, u32)],
    k: usize,
    edge_cov_cutoff: u32,
    merge_level: usize,
    avg_read_len: usize,
) -> Vec<Contig> {
    if raw_edges.is_empty() {
        return Vec::new();
    }
    // On short reads (<= 75 bp), k-mer coverage drops rapidly (e.g. 50 bp at k=31),
    // so cov==1 edges are retained for topology-aware tip/bubble cleaning.
    // On longer reads (>= 100 bp), default -D 1 filters singleton error edges directly.
    let hard_min_cov =
        if edge_cov_cutoff == 0 || (edge_cov_cutoff == 1 && avg_read_len > 0 && avg_read_len <= 75)
        {
            1
        } else {
            edge_cov_cutoff.saturating_add(1).max(1)
        };

    let mut cur_edges: Vec<(u64, u32)> = raw_edges
        .iter()
        .copied()
        .filter(|&(_, c)| c >= hard_min_cov)
        .collect();
    if cur_edges.is_empty() {
        cur_edges = raw_edges.to_vec();
    }
    // Build orig_map from filtered cur_edges (not raw_edges) to avoid storing
    // millions of discarded singleton error edges.
    let orig_map = FlatEdgeMap::from_sorted_slice(&cur_edges);

    let max_tip_len = 2 * k + 15;
    let max_bubble_len = 2 * k + 35;

    let mut edge_map = FlatEdgeMap::from_sorted_slice(&cur_edges);
    let mut unitigs = compact_unitigs_with_map(&cur_edges, &mut edge_map, k);

    for _round in 0..4 {
        if unitigs.is_empty() {
            break;
        }
        let mask_e = kmer_mask(k + 1);
        let mut keep = vec![true; unitigs.len()];
        let mut removed = 0usize;

        // Pass A: tip clipping & short low-cov isolated removal
        for (i, u) in unitigs.iter().enumerate() {
            let max_iso_len = if u.cov <= 1.25 { 220 } else { k + 25 };
            if u.seq.len() <= max_tip_len || u.seq.len() <= max_iso_len {
                if let Some((sv, ev)) = unitig_endpoints_u64(&u.seq, k) {
                    let (_, s_in) = in_neighbors(sv, k, &edge_map);
                    let (_, s_out) = out_neighbors(sv, k, &edge_map, mask_e);
                    let (_, e_in) = in_neighbors(ev, k, &edge_map);
                    let (_, e_out) = out_neighbors(ev, k, &edge_map, mask_e);

                    let start_dead = s_in == 0 && s_out == 1;
                    let end_dead = e_out == 0 && e_in == 1;
                    let isolated = start_dead && end_dead;

                    let drop_iso = isolated
                        && u.seq.len() <= max_iso_len
                        && u.cov <= (edge_cov_cutoff as f64).max(1.25);
                    let drop_tip = u.seq.len() <= max_tip_len
                        && ((start_dead && (e_out >= 1 || e_in >= 2))
                            || (end_dead && (s_in >= 1 || s_out >= 2)))
                        && ((u.seq.len() <= 2 * k + 5 && u.cov <= 2.5)
                            || (u.seq.len() <= k + 20 && u.cov <= 4.0));
                    if drop_iso || drop_tip {
                        keep[i] = false;
                        removed += 1;
                    }
                }
            }
        }

        // Pass B: bubble merging (same canonical endpoint pair, similar length)
        if merge_level > 0 {
            let mut by_pair: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
            for (i, u) in unitigs.iter().enumerate() {
                if !keep[i] || u.seq.len() > max_bubble_len {
                    continue;
                }
                if let Some((sv, ev)) = unitig_endpoints_u64(&u.seq, k) {
                    let cs = sv.min(revcomp_u64(sv, k));
                    let ce = ev.min(revcomp_u64(ev, k));
                    let key = if cs <= ce { (cs, ce) } else { (ce, cs) };
                    by_pair.entry(key).or_default().push(i);
                }
            }
            let len_tol = match merge_level {
                1 => 3usize,
                2 => 8usize,
                _ => 15usize,
            };
            for idxs in by_pair.values() {
                if idxs.len() < 2 {
                    continue;
                }
                // Keep highest-coverage (tie-break longest, then lowest index)
                let best = *idxs
                    .iter()
                    .max_by(|&&a, &&b| {
                        unitigs[a]
                            .cov
                            .total_cmp(&unitigs[b].cov)
                            .then_with(|| unitigs[a].seq.len().cmp(&unitigs[b].seq.len()))
                            .then_with(|| b.cmp(&a))
                    })
                    .unwrap();
                let best_len = unitigs[best].seq.len();
                for &idx in idxs {
                    if idx == best || !keep[idx] {
                        continue;
                    }
                    let diff = unitigs[idx].seq.len().abs_diff(best_len);
                    if diff <= len_tol {
                        keep[idx] = false;
                        removed += 1;
                    }
                }
            }
        }

        if removed == 0 {
            break;
        }
        let surviving: Vec<Contig> = unitigs
            .into_iter()
            .enumerate()
            .filter_map(|(i, u)| if keep[i] { Some(u) } else { None })
            .collect();
        cur_edges = collect_edges_from_unitigs(&surviving, k, &orig_map);
        edge_map = FlatEdgeMap::from_sorted_slice(&cur_edges);
        unitigs = compact_unitigs_with_map(&cur_edges, &mut edge_map, k);
    }

    unitigs
}

pub fn write_contigs_fasta(path: &Path, contigs: &[Contig]) -> Result<(), String> {
    let f = File::create(path)
        .map_err(|e| format!("failed to create contig file '{}': {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    for c in contigs {
        writeln!(
            w,
            ">{} length {} cvg_{:.6}_tip_0",
            c.id,
            c.seq.len(),
            c.cov
        )
        .map_err(|e| e.to_string())?;
        for chunk in c.seq.chunks(60) {
            w.write_all(chunk).map_err(|e| e.to_string())?;
            w.write_all(b"\n").map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

pub fn read_contigs_fasta(path: &Path) -> Result<Vec<Contig>, String> {
    let f = File::open(path)
        .map_err(|e| format!("failed to open contig file '{}': {e}", path.display()))?;
    let r = BufReader::new(f);
    let mut contigs = Vec::new();
    let mut cur_id = 0usize;
    let mut cur_cov = 1.0f64;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut in_rec = false;

    for line_res in r.lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(hdr) = trimmed.strip_prefix('>') {
            if in_rec {
                contigs.push(Contig {
                    id: cur_id,
                    seq: std::mem::take(&mut cur_seq),
                    cov: cur_cov,
                });
            }
            let mut parts = hdr.split_whitespace();
            cur_id = parts
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(contigs.len() + 1);
            cur_cov = 1.0;
            for tok in parts {
                if let Some(rest) = tok.strip_prefix("cvg_") {
                    if let Some(num) = rest.split('_').next() {
                        if let Ok(v) = num.parse::<f64>() {
                            cur_cov = v;
                        }
                    }
                }
            }
            in_rec = true;
        } else if in_rec {
            cur_seq.extend_from_slice(trimmed.as_bytes());
        }
    }
    if in_rec {
        contigs.push(Contig {
            id: cur_id,
            seq: cur_seq,
            cov: cur_cov,
        });
    }
    Ok(contigs)
}
