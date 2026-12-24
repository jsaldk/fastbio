//! Deterministic de Bruijn graph unitig compaction, Tour Bus simplification,
//! coverage filtering, paired-end scaffolding, and Velvet-compatible output.

use crate::fast_hash::{FxHashMap, FxHashSet};
use crate::graph::KmerTable;
use crate::kmer::{base_to_char, canonicalize, comp_base, decode_kmer_codes, kmer_mask, revcomp_u64, step_fwd};
use crate::seqio::ReadSet;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct VelvetgOpts {
    pub dir: String,
    pub cov_cutoff: Option<f64>,
    pub cov_cutoff_auto: bool,
    pub exp_cov: Option<f64>,
    pub exp_cov_auto: bool,
    pub ins_length: Option<i64>,
    pub ins_length_sd: Option<i64>,
    pub min_contig_lgth: Option<usize>,
    pub max_coverage: Option<f64>,
    pub scaffolding: bool,
    pub max_branch_length: usize,
    pub max_divergence: f64,
    pub max_gap_count: usize,
    pub min_pair_count: usize,
    pub read_trkg: bool,
    pub amos_file: bool,
    pub unused_reads: bool,
    pub cmdline: String,
}

impl VelvetgOpts {
    pub fn new(dir: String) -> Self {
        Self {
            dir,
            cov_cutoff: None,
            cov_cutoff_auto: false,
            exp_cov: None,
            exp_cov_auto: false,
            ins_length: None,
            ins_length_sd: None,
            min_contig_lgth: None,
            max_coverage: None,
            scaffolding: true,
            max_branch_length: 100,
            max_divergence: 0.2,
            max_gap_count: 3,
            min_pair_count: 5,
            read_trkg: false,
            amos_file: false,
            unused_reads: false,
            cmdline: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Unitig {
    pub seq: Vec<u8>,
    pub cov_sum: u64,
    pub kmer_count: usize,
    pub in_deg: u8,
    pub out_deg: u8,
}

impl Unitig {
    pub fn mean_cov(&self) -> f64 {
        if self.kmer_count == 0 {
            0.0
        } else {
            self.cov_sum as f64 / self.kmer_count as f64
        }
    }
}

#[derive(Debug, Clone)]
pub struct AssemblyResult {
    pub contigs: Vec<Unitig>,
    pub exp_cov: Option<f64>,
    pub cov_cutoff_used: Option<f64>,
    pub total_len: usize,
    pub n50: usize,
    pub max_len: usize,
    pub tips_clipped: usize,
    pub bubbles_merged: usize,
    pub scaffold_joins: usize,
}

#[inline]
fn out_bases(table: &KmerTable, key: u64, is_fwd: bool) -> (u8, [u8; 4]) {
    let mut bases = [0u8; 4];
    let mut n = 0u8;
    if let Some(e) = table.entries.get(&key) {
        let off = if is_fwd { 0 } else { 4 };
        for b in 0..4u8 {
            if e.edge_cov[off + b as usize] > 0 {
                bases[n as usize] = b;
                n += 1;
            }
        }
    }
    (n, bases)
}

#[inline]
fn clear_edge_sym(table: &mut KmerTable, key: u64, is_fwd: bool, b: u8, k: u32, mask: u64) {
    if let Some(e) = table.entries.get_mut(&key) {
        e.set_edge_count(is_fwd, b, 0);
    }
    let (nkey, nfwd, back_b) = step_fwd(key, is_fwd, b, k, mask);
    if let Some(ne) = table.entries.get_mut(&nkey) {
        ne.set_edge_count(!nfwd, back_b, 0);
    }
}

/// Estimates coverage of unique regions (weighted median of k-mer coverages).
pub fn estimate_exp_cov(table: &KmerTable) -> f64 {
    let mut hist: BTreeMap<u32, u64> = BTreeMap::new();
    let mut total = 0u64;
    for e in table.entries.values() {
        if e.count >= 2 {
            *hist.entry(e.count).or_insert(0) += 1;
            total += 1;
        }
    }
    if total == 0 {
        return 1.0;
    }
    let mut acc = 0u64;
    let half = total / 2;
    for (&cov, &cnt) in &hist {
        acc += cnt;
        if acc >= half {
            return cov as f64;
        }
    }
    1.0
}

/// Clips short dead-end tips branching off higher-coverage/longer backbone edges.
fn clip_tips(table: &mut KmerTable, keys: &[u64], max_tip_len: usize) -> usize {
    let k = table.k;
    let mask = kmer_mask(k);

    let mut clipped = 0usize;
    let mut edges_to_drop: Vec<(u64, bool, u8)> = Vec::new();

    for &key in keys {
        for is_fwd in [true, false] {
            let (deg, bases) = out_bases(table, key, is_fwd);
            if deg < 2 {
                continue;
            }
            let mut info: Vec<(u8, usize, f64, bool, Vec<(u64, bool, u8)>)> = Vec::new();
            for i in 0..deg as usize {
                let b = bases[i];
                let mut path_edges = vec![(key, is_fwd, b)];
                let (mut ck, mut cf, _) = step_fwd(key, is_fwd, b, k, mask);
                let mut len = 1usize;
                let mut cov_sum = 0u64;
                let mut is_dead_end = false;

                loop {
                    let c_entry = match table.entries.get(&ck) {
                        Some(e) => *e,
                        None => {
                            is_dead_end = true;
                            break;
                        }
                    };
                    cov_sum += c_entry.count as u64;
                    let (in_d, _) = out_bases(table, ck, !cf);
                    let (out_d, obases) = out_bases(table, ck, cf);
                    if in_d > 1 {
                        // Converged back into another branch: not a tip.
                        break;
                    }
                    if out_d == 0 {
                        is_dead_end = true;
                        break;
                    }
                    if out_d > 1 {
                        break;
                    }
                    if len >= max_tip_len {
                        break;
                    }
                    let nb = obases[0];
                    path_edges.push((ck, cf, nb));
                    let (nk, nf, _) = step_fwd(ck, cf, nb, k, mask);
                    ck = nk;
                    cf = nf;
                    len += 1;
                }
                let mean_cov = cov_sum as f64 / len.max(1) as f64;
                info.push((b, len, mean_cov, is_dead_end, path_edges));
            }

            let best_len = info.iter().map(|x| x.1).max().unwrap_or(0);
            let best_non_tip_cov = info
                .iter()
                .filter(|x| !x.3)
                .map(|x| x.2)
                .fold(0.0f64, f64::max);
            let has_non_tip = info.iter().any(|x| !x.3);

            for (b, len, mean_cov, is_dead, path_edges) in info {
                if !is_dead || len > max_tip_len {
                    continue;
                }
                let fork_edge_cov = table
                    .entries
                    .get(&key)
                    .map(|e| e.edge_count(is_fwd, b))
                    .unwrap_or(0);
                let max_fork_edge_cov = (0..deg as usize)
                    .map(|j| {
                        table
                            .entries
                            .get(&key)
                            .map(|e| e.edge_count(is_fwd, bases[j]))
                            .unwrap_or(0)
                    })
                    .max()
                    .unwrap_or(0);

                let clearly_worse = (has_non_tip && (mean_cov <= best_non_tip_cov || fork_edge_cov < max_fork_edge_cov))
                    || (!has_non_tip && len < best_len);
                if clearly_worse {
                    edges_to_drop.extend(path_edges);
                    clipped += 1;
                }
            }
        }
    }

    for (k0, s0, b0) in edges_to_drop {
        clear_edge_sym(table, k0, s0, b0, k, mask);
    }
    clipped
}

/// Simple deterministic bubble merger (Tour Bus-style short reconverging paths).
fn merge_bubbles(
    table: &mut KmerTable,
    keys: &[u64],
    max_branch_len: usize,
    max_divergence: f64,
    max_gap_count: usize,
) -> usize {
    let k = table.k;
    let mask = kmer_mask(k);

    let mut merged = 0usize;
    let mut edges_to_drop: Vec<(u64, bool, u8)> = Vec::new();
    let mut handled: FxHashSet<(u64, bool)> = FxHashSet::default();

    for &key in keys {
        for is_fwd in [true, false] {
            let (deg, bases) = out_bases(table, key, is_fwd);
            if deg < 2 || handled.contains(&(key, is_fwd)) {
                continue;
            }

            struct Branch {
                seq: Vec<u8>,
                edges: Vec<(u64, bool, u8)>,
                end_key: u64,
                end_fwd: bool,
                cov_sum: u64,
            }

            let mut branches: Vec<Branch> = Vec::new();
            for i in 0..deg as usize {
                let b = bases[i];
                let mut seq = vec![b];
                let mut edges = vec![(key, is_fwd, b)];
                let (mut ck, mut cf, _) = step_fwd(key, is_fwd, b, k, mask);
                let mut cov_sum = 0u64;
                let mut hit_target = false;

                while seq.len() <= max_branch_len {
                    let c_entry = match table.entries.get(&ck) {
                        Some(e) => *e,
                        None => break,
                    };
                    cov_sum += c_entry.count as u64;
                    let (in_d, _) = out_bases(table, ck, !cf);
                    if in_d >= 2 {
                        hit_target = true;
                        break;
                    }
                    let (out_d, obases) = out_bases(table, ck, cf);
                    if out_d != 1 {
                        break;
                    }
                    let nb = obases[0];
                    seq.push(nb);
                    edges.push((ck, cf, nb));
                    let (nk, nf, _) = step_fwd(ck, cf, nb, k, mask);
                    ck = nk;
                    cf = nf;
                }
                if hit_target {
                    branches.push(Branch {
                        seq,
                        edges,
                        end_key: ck,
                        end_fwd: cf,
                        cov_sum,
                    });
                }
            }

            if branches.len() < 2 {
                continue;
            }

            for i in 0..branches.len() {
                for j in (i + 1)..branches.len() {
                    let a = &branches[i];
                    let b = &branches[j];
                    if a.end_key != b.end_key || a.end_fwd != b.end_fwd {
                        continue;
                    }
                    let len_diff = a.seq.len().abs_diff(b.seq.len());
                    if len_diff > max_gap_count {
                        continue;
                    }
                    let min_l = a.seq.len().min(b.seq.len());
                    let max_l = a.seq.len().max(b.seq.len()).max(1);
                    let mut mism = len_diff;
                    for p in 0..min_l {
                        if a.seq[p] != b.seq[p] {
                            mism += 1;
                        }
                    }
                    if (mism as f64) / (max_l as f64) > max_divergence {
                        continue;
                    }
                    let loser = if a.cov_sum > b.cov_sum || (a.cov_sum == b.cov_sum && a.seq <= b.seq) {
                        b
                    } else {
                        a
                    };
                    edges_to_drop.extend(loser.edges.iter().copied());
                    handled.insert((key, is_fwd));
                    handled.insert((loser.end_key, !loser.end_fwd));
                    merged += 1;
                    break;
                }
            }
        }
    }

    for (k0, s0, b0) in edges_to_drop {
        clear_edge_sym(table, k0, s0, b0, k, mask);
    }
    merged
}

/// Deterministic maximal non-branching unitig compaction on the bidirected de Bruijn graph.
pub fn compact_unitigs(table: &KmerTable) -> Vec<Unitig> {
    let mut keys: Vec<u64> = table.entries.keys().copied().collect();
    keys.sort_unstable();
    compact_unitigs_with_keys(table, &keys)
}

fn compact_unitigs_with_keys(table: &KmerTable, keys: &[u64]) -> Vec<Unitig> {
    let k = table.k;
    let mask = kmer_mask(k);

    let mut visited_edges: FxHashMap<u64, u8> = FxHashMap::with_capacity_and_hasher(keys.len(), Default::default());
    let mut visited_nodes: FxHashSet<u64> = FxHashSet::with_capacity_and_hasher(keys.len(), Default::default());
    let mut unitigs: Vec<Unitig> = Vec::new();

    let is_visited = |vis: &FxHashMap<u64, u8>, key: u64, is_fwd: bool, b: u8| -> bool {
        let bit = 1u8 << ((if is_fwd { 0 } else { 4 }) + (b & 3));
        vis.get(&key).map(|m| (m & bit) != 0).unwrap_or(false)
    };

    let mark_edge = |vis: &mut FxHashMap<u64, u8>, key: u64, is_fwd: bool, b: u8| -> bool {
        let (nk, nf, back_b) = step_fwd(key, is_fwd, b, k, mask);
        let bit1 = 1u8 << ((if is_fwd { 0 } else { 4 }) + (b & 3));
        let e1 = vis.entry(key).or_insert(0);
        let a = (*e1 & bit1) == 0;
        *e1 |= bit1;
        let bit2 = 1u8 << ((if !nf { 0 } else { 4 }) + (back_b & 3));
        let e2 = vis.entry(nk).or_insert(0);
        let b2 = (*e2 & bit2) == 0;
        *e2 |= bit2;
        a || b2
    };

    // Pass 1: start from every branching/dead-end node's outgoing edges.
    for &key in keys {
        for is_fwd in [true, false] {
            let (in_d, _) = out_bases(table, key, !is_fwd);
            let (out_d, obases) = out_bases(table, key, is_fwd);
            if out_d == 0 || (in_d == 1 && out_d == 1) {
                continue;
            }
            for i in 0..out_d as usize {
                let first_b = obases[i];
                if is_visited(&visited_edges, key, is_fwd, first_b) {
                    continue;
                }
                let start_kmer = if is_fwd { key } else { revcomp_u64(key, k) };
                let mut seq = decode_kmer_codes(start_kmer, k);
                let mut cov_sum = table.entries[&key].count as u64;
                let mut kmer_count = 1usize;
                visited_nodes.insert(key);

                let mut ck = key;
                let mut cf = is_fwd;
                let mut nb = first_b;
                let end_out_deg;

                loop {
                    mark_edge(&mut visited_edges, ck, cf, nb);
                    seq.push(nb);
                    let (nk, nf, _) = step_fwd(ck, cf, nb, k, mask);
                    if let Some(ne) = table.entries.get(&nk) {
                        cov_sum += ne.count as u64;
                    }
                    kmer_count += 1;
                    visited_nodes.insert(nk);

                    let (nin_d, _) = out_bases(table, nk, !nf);
                    let (nout_d, nobases) = out_bases(table, nk, nf);
                    if nin_d != 1 || nout_d != 1 {
                        end_out_deg = nout_d;
                        break;
                    }
                    if is_visited(&visited_edges, nk, nf, nobases[0]) {
                        end_out_deg = nout_d;
                        break;
                    }
                    ck = nk;
                    cf = nf;
                    nb = nobases[0];
                }

                unitigs.push(Unitig {
                    seq,
                    cov_sum,
                    kmer_count,
                    in_deg: in_d,
                    out_deg: end_out_deg,
                });
            }
        }
    }

    // Pass 2: pure isolated cycles (every node has in_d == 1 && out_d == 1).
    for &key in keys {
        if visited_nodes.contains(&key) {
            continue;
        }
        let (in_d, _) = out_bases(table, key, false);
        let (out_d, obases) = out_bases(table, key, true);
        if in_d == 1 && out_d == 1 {
            let mut seq = decode_kmer_codes(key, k);
            let mut cov_sum = table.entries[&key].count as u64;
            let mut kmer_count = 1usize;
            visited_nodes.insert(key);
            let mut ck = key;
            let mut cf = true;
            let mut nb = obases[0];
            loop {
                if !mark_edge(&mut visited_edges, ck, cf, nb) {
                    break;
                }
                let (nk, nf, _) = step_fwd(ck, cf, nb, k, mask);
                if nk == key && nf == true {
                    break;
                }
                seq.push(nb);
                if let Some(ne) = table.entries.get(&nk) {
                    cov_sum += ne.count as u64;
                }
                kmer_count += 1;
                visited_nodes.insert(nk);
                let (nout_d, nobases) = out_bases(table, nk, nf);
                if nout_d != 1 {
                    break;
                }
                ck = nk;
                cf = nf;
                nb = nobases[0];
            }
            unitigs.push(Unitig {
                seq,
                cov_sum,
                kmer_count,
                in_deg: 1,
                out_deg: 1,
            });
        } else if in_d == 0 && out_d == 0 {
            visited_nodes.insert(key);
            unitigs.push(Unitig {
                seq: decode_kmer_codes(key, k),
                cov_sum: table.entries[&key].count as u64,
                kmer_count: 1,
                in_deg: 0,
                out_deg: 0,
            });
        }
    }

    unitigs
}

fn compute_n50_and_totals(contigs: &[Unitig]) -> (usize, usize, usize) {
    let mut lens: Vec<usize> = contigs.iter().map(|c| c.seq.len()).collect();
    lens.sort_unstable_by(|a, b| b.cmp(a));
    let total: usize = lens.iter().sum();
    let max_len = lens.first().copied().unwrap_or(0);
    let half = (total + 1) / 2;
    let mut acc = 0usize;
    let mut n50 = 0usize;
    for l in lens {
        acc += l;
        if acc >= half {
            n50 = l;
            break;
        }
    }
    (total, n50, max_len)
}

/// Optional deterministic paired-end scaffolding using unique terminal k-mer anchors.
fn scaffold_paired_end(
    mut contigs: Vec<Unitig>,
    reads: &ReadSet,
    k: u32,
    ins_length: i64,
    ins_sd: i64,
    min_pair_count: usize,
    min_contig_lgth: usize,
) -> (Vec<Unitig>, usize) {
    if contigs.len() < 2 || reads.len() < 2 || k > 31 {
        return (contigs, 0);
    }
    let ku = k as usize;
    let mask = kmer_mask(k);
    let shift = 2 * (k - 1);
    let window = (ins_length.max(200) + 3 * ins_sd.max(50)) as usize;

    // Map unique k-mers in contig ends -> (contig_idx, pos, is_fwd_on_contig).
    let mut anchor: FxHashMap<u64, Option<(usize, usize, bool)>> = FxHashMap::default();
    for (cidx, c) in contigs.iter().enumerate() {
        if c.seq.len() < min_contig_lgth.max(ku) {
            continue;
        }
        let ranges = if c.seq.len() <= window * 2 {
            vec![(0usize, c.seq.len())]
        } else {
            vec![(0usize, window), (c.seq.len() - window, c.seq.len())]
        };
        for (rs, re) in ranges {
            if re - rs < ku {
                continue;
            }
            let mut fwd = 0u64;
            let mut rc = 0u64;
            let mut valid = 0usize;
            for pos in rs..re {
                let b = c.seq[pos];
                if b > 3 {
                    valid = 0;
                    fwd = 0;
                    rc = 0;
                    continue;
                }
                fwd = ((fwd << 2) | b as u64) & mask;
                rc = (rc >> 2) | ((3u64 - b as u64) << shift);
                valid += 1;
                if valid >= ku {
                    let (key, is_fwd) = canonicalize(fwd, rc);
                    let start_pos = pos + 1 - ku;
                    anchor
                        .entry(key)
                        .and_modify(|v| {
                            if v.is_some() {
                                *v = None;
                            }
                        })
                        .or_insert(Some((cidx, start_pos, is_fwd)));
                }
            }
        }
    }

    let map_read = |seq: &[u8]| -> Option<(usize, usize, bool)> {
        if seq.len() < ku {
            return None;
        }
        let mut fwd = 0u64;
        let mut rc = 0u64;
        let mut valid = 0usize;
        for (i, &b) in seq.iter().enumerate() {
            if b > 3 {
                valid = 0;
                fwd = 0;
                rc = 0;
                continue;
            }
            fwd = ((fwd << 2) | b as u64) & mask;
            rc = (rc >> 2) | ((3u64 - b as u64) << shift);
            valid += 1;
            if valid >= ku {
                let (key, r_fwd) = canonicalize(fwd, rc);
                if let Some(Some((cidx, cpos, c_fwd))) = anchor.get(&key) {
                    let read_fwd = r_fwd == *c_fwd;
                    let approx_pos = if read_fwd {
                        cpos.saturating_sub(i + 1 - ku)
                    } else {
                        cpos.saturating_add(i + 1 - ku)
                    };
                    return Some((*cidx, approx_pos, read_fwd));
                }
            }
        }
        None
    };

    // Link key: ((c1, end1_is_3p), (c2, end2_is_3p)) with c1 < c2.
    let mut links: BTreeMap<((usize, bool), (usize, bool)), (usize, i64)> = BTreeMap::new();
    let max_dist = ins_length.max(200) + 4 * ins_sd.max(50);

    let mut i = 0usize;
    while i + 1 < reads.len() {
        if !reads.is_mate2[i] && reads.is_mate2[i + 1] {
            let r1 = reads.read_codes(i);
            let r2 = reads.read_codes(i + 1);
            if let (Some((c1, p1, f1)), Some((c2, p2, f2))) = (map_read(r1), map_read(r2)) {
                if c1 != c2 {
                    let l1 = contigs[c1].seq.len() as i64;
                    let l2 = contigs[c2].seq.len() as i64;
                    let d1 = if f1 { l1 - p1 as i64 } else { p1 as i64 + r1.len() as i64 };
                    let d2 = if f2 { l2 - p2 as i64 } else { p2 as i64 + r2.len() as i64 };
                    if d1 >= 0 && d2 >= 0 && d1 + d2 <= max_dist {
                        let gap = ins_length - (d1 + d2);
                        let e1 = (c1, f1);
                        let e2 = (c2, f2);
                        let key = if e1 < e2 { (e1, e2) } else { (e2, e1) };
                        let entry = links.entry(key).or_insert((0, 0));
                        entry.0 += 1;
                        entry.1 += gap;
                    }
                }
            }
            i += 2;
        } else {
            i += 1;
        }
    }

    // Collect strong unambiguous links sorted deterministically by support desc, key asc.
    let mut strong: Vec<(usize, i64, (usize, bool), (usize, bool))> = links
        .into_iter()
        .filter(|(_, (cnt, _))| *cnt >= min_pair_count)
        .map(|((e1, e2), (cnt, gap_sum))| (cnt, gap_sum / cnt as i64, e1, e2))
        .collect();
    strong.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)).then_with(|| a.3.cmp(&b.3)));

    let mut used_end: FxHashSet<(usize, bool)> = FxHashSet::default();
    let mut merged_contig: Vec<bool> = vec![false; contigs.len()];
    let mut joins = 0usize;

    for (_cnt, gap, (c1, f1), (c2, f2)) in strong {
        if merged_contig[c1] || merged_contig[c2] {
            continue;
        }
        if used_end.contains(&(c1, f1)) || used_end.contains(&(c2, f2)) {
            continue;
        }
        let n_gap = gap.clamp(10, 5000) as usize;
        let mut s1 = if f1 {
            contigs[c1].seq.clone()
        } else {
            contigs[c1].seq.iter().rev().map(|&b| comp_base(b)).collect()
        };
        let s2: Vec<u8> = if f2 {
            contigs[c2].seq.iter().rev().map(|&b| comp_base(b)).collect()
        } else {
            contigs[c2].seq.clone()
        };
        s1.resize(s1.len() + n_gap, 4); // N gap
        s1.extend_from_slice(&s2);

        contigs[c1].seq = s1;
        contigs[c1].cov_sum += contigs[c2].cov_sum;
        contigs[c1].kmer_count += contigs[c2].kmer_count;
        merged_contig[c2] = true;
        used_end.insert((c1, f1));
        used_end.insert((c2, f2));
        joins += 1;
    }

    let out = contigs
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| !merged_contig[*idx])
        .map(|(_, c)| c)
        .collect();
    (out, joins)
}

pub fn run_assembly(
    table: &mut KmerTable,
    reads: &ReadSet,
    opts: &VelvetgOpts,
) -> Result<AssemblyResult, String> {
    let k = table.k;
    let exp_cov_est = estimate_exp_cov(table);

    let exp_cov = if opts.exp_cov_auto {
        Some(exp_cov_est)
    } else {
        opts.exp_cov
    };
    let cov_cutoff_used = if opts.cov_cutoff_auto {
        let base = exp_cov.unwrap_or(exp_cov_est);
        Some((base * 0.5).max(1.5))
    } else {
        opts.cov_cutoff
    };

    let min_edge_prune = if exp_cov_est >= 8.0 { 2 } else { 1 };
    if min_edge_prune > 1 {
        table.prune_error_edges(min_edge_prune);
    }

    let mut keys: Vec<u64> = table.entries.keys().copied().collect();
    keys.sort_unstable();

    let max_tip_len = (2 * k as usize).max(32);
    let mut tips_clipped = 0usize;
    let mut bubbles_merged = 0usize;

    for _ in 0..3 {
        let t = clip_tips(table, &keys, max_tip_len);
        let b = merge_bubbles(table, &keys, opts.max_branch_length, opts.max_divergence, opts.max_gap_count);
        tips_clipped += t;
        bubbles_merged += b;
        if t == 0 && b == 0 {
            break;
        }
    }

    let mut unitigs = compact_unitigs_with_keys(table, &keys);

    // Clear edges of low/high-coverage unitigs and re-compact so broken backbones heal.
    if cov_cutoff_used.is_some() || opts.max_coverage.is_some() {
        let mask = kmer_mask(k);
        let shift = 2 * (k - 1);
        let ku = k as usize;
        let mut pruned_any = false;
        for u in &unitigs {
            let c = u.mean_cov();
            let drop = cov_cutoff_used.map(|mc| c < mc).unwrap_or(false)
                || opts.max_coverage.map(|xc| c > xc).unwrap_or(false);
            if !drop || u.seq.len() <= ku {
                continue;
            }
            pruned_any = true;
            let mut fwd = 0u64;
            let mut rc = 0u64;
            let mut prev_k = 0u64;
            let mut prev_f = true;
            for (idx, &b) in u.seq.iter().enumerate() {
                if b > 3 {
                    fwd = 0;
                    rc = 0;
                    continue;
                }
                fwd = ((fwd << 2) | b as u64) & mask;
                rc = (rc >> 2) | ((3u64 - b as u64) << shift);
                if idx + 1 >= ku {
                    let (ck, cf) = canonicalize(fwd, rc);
                    if idx + 1 > ku {
                        clear_edge_sym(table, prev_k, prev_f, b, k, mask);
                    }
                    prev_k = ck;
                    prev_f = cf;
                }
            }
        }
        if pruned_any {
            tips_clipped += clip_tips(table, &keys, max_tip_len);
            bubbles_merged += merge_bubbles(
                table,
                &keys,
                opts.max_branch_length,
                opts.max_divergence,
                opts.max_gap_count,
            );
            unitigs = compact_unitigs_with_keys(table, &keys);
        }
    }

    let min_len = opts.min_contig_lgth.unwrap_or((2 * k) as usize);

    unitigs.retain(|u| {
        let c = u.mean_cov();
        if let Some(min_c) = cov_cutoff_used {
            if c < min_c {
                return false;
            }
        }
        if let Some(max_c) = opts.max_coverage {
            if c > max_c {
                return false;
            }
        }
        true
    });

    let mut scaffold_joins = 0usize;
    if opts.scaffolding {
        if let Some(ins_len) = opts.ins_length {
            if ins_len > 0 && reads.is_mate2.iter().any(|&m| m) {
                let sd = opts.ins_length_sd.unwrap_or((ins_len / 10).max(10));
                let (s_out, joins) = scaffold_paired_end(
                    unitigs,
                    reads,
                    k,
                    ins_len,
                    sd,
                    opts.min_pair_count,
                    min_len,
                );
                unitigs = s_out;
                scaffold_joins = joins;
            }
        }
    }

    unitigs.retain(|u| u.seq.len() >= min_len);
    unitigs.sort_by(|a, b| Reverse(a.seq.len()).cmp(&Reverse(b.seq.len())).then_with(|| a.seq.cmp(&b.seq)));

    let (total_len, n50, max_len) = compute_n50_and_totals(&unitigs);

    Ok(AssemblyResult {
        contigs: unitigs,
        exp_cov,
        cov_cutoff_used,
        total_len,
        n50,
        max_len,
        tips_clipped,
        bubbles_merged,
        scaffold_joins,
    })
}

pub fn write_outputs(dir: &Path, res: &AssemblyResult, k: u32, opts: &VelvetgOpts) -> Result<(), String> {
    let contigs_path = dir.join("contigs.fa");
    let mut cf = BufWriter::with_capacity(
        1 << 20,
        File::create(&contigs_path).map_err(|e| format!("cannot create '{}': {e}", contigs_path.display()))?,
    );
    let stats_path = dir.join("stats.txt");
    let mut sf = BufWriter::with_capacity(
        1 << 16,
        File::create(&stats_path).map_err(|e| format!("cannot create '{}': {e}", stats_path.display()))?,
    );
    writeln!(sf, "ID\tlgth\tout\tin\tlong_cov\tshort1_cov\tshort1_Ocov\tshort2_cov\tshort2_Ocov")
        .map_err(|e| e.to_string())?;

    let mut line_buf = [0u8; 61];
    for (idx, c) in res.contigs.iter().enumerate() {
        let id = idx + 1;
        let len = c.seq.len();
        let cov = c.mean_cov();
        writeln!(cf, ">NODE_{id}_length_{len}_cov_{cov:.6}").map_err(|e| e.to_string())?;
        for chunk in c.seq.chunks(60) {
            for (j, &b) in chunk.iter().enumerate() {
                line_buf[j] = if b <= 3 { base_to_char(b) } else { b'N' };
            }
            line_buf[chunk.len()] = b'\n';
            cf.write_all(&line_buf[..chunk.len() + 1]).map_err(|e| e.to_string())?;
        }
        let k_len = len.saturating_sub(k as usize - 1).max(1);
        writeln!(
            sf,
            "{id}\t{k_len}\t{}\t{}\t0.000000\t{cov:.6}\t{cov:.6}\t0.000000\t0.000000",
            c.out_deg, c.in_deg
        )
        .map_err(|e| e.to_string())?;
    }
    cf.flush().map_err(|e| e.to_string())?;
    sf.flush().map_err(|e| e.to_string())?;

    if opts.unused_reads {
        let f = File::create(dir.join("UnusedReads.fa")).map_err(|e| e.to_string())?;
        drop(f);
    }
    if opts.amos_file {
        let mut f = File::create(dir.join("velvet_asm.afg")).map_err(|e| e.to_string())?;
        writeln!(f, "{{UNV\niid:1\neid:velvet-fast\n}}").map_err(|e| e.to_string())?;
    }

    let log_path = dir.join("Log");
    let mut lf = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| e.to_string())?;
    writeln!(lf, "{}", opts.cmdline).map_err(|e| e.to_string())?;
    writeln!(
        lf,
        "Final graph has {} nodes and n50 of {}, max {}, total {}, using {} reads",
        res.contigs.len(),
        res.n50,
        res.max_len,
        res.total_len,
        0
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}
