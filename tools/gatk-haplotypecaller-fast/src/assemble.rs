use std::collections::{BTreeMap, BTreeSet};

use crate::pairhmm::{normalize_base, SplitMix64};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssembledHaplotype {
    pub sequence: String,
    pub total_support: usize,
    pub min_support: usize,
    pub length: usize,
}

#[derive(Clone, Debug)]
pub struct AssemblyReport {
    pub num_reads: usize,
    pub k: usize,
    pub min_support: usize,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub num_pruned_edges: usize,
    pub num_sources: usize,
    pub num_sinks: usize,
    pub haplotypes: Vec<AssembledHaplotype>,
}

type EdgeList = Vec<(Vec<u8>, u8, usize)>;
type AdjMap = BTreeMap<Vec<u8>, EdgeList>;

/// Deterministic local de Bruijn graph builder and source-to-sink haplotype path extractor.
pub fn assemble_local_debruijn(
    reads: &[Vec<u8>],
    k: usize,
    min_support: usize,
    max_haplotypes: usize,
) -> Result<AssemblyReport, String> {
    if k < 3 {
        return Err(format!("k-mer size must be >= 3 (got {k})"));
    }
    let node_len = k - 1;

    // Count directed k-mer edges in deterministic BTreeMap order.
    let mut edge_counts: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
    for raw in reads {
        if raw.len() < k {
            continue;
        }
        let seq: Vec<u8> = raw.iter().map(|&b| normalize_base(b)).collect();
        for win in seq.windows(k) {
            if win.contains(&b'N') {
                continue;
            }
            *edge_counts.entry(win.to_vec()).or_insert(0) += 1;
        }
    }

    let mut adj: AdjMap = BTreeMap::new();
    let mut in_deg: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
    let mut nodes: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut num_pruned = 0_usize;
    let mut num_edges = 0_usize;

    for (kmer, count) in edge_counts {
        if count < min_support {
            num_pruned += 1;
            continue;
        }
        let u = kmer[..node_len].to_vec();
        let v = kmer[1..].to_vec();
        let edge_base = kmer[node_len];
        nodes.insert(u.clone());
        nodes.insert(v.clone());
        adj.entry(u).or_default().push((v.clone(), edge_base, count));
        *in_deg.entry(v).or_insert(0) += 1;
        num_edges += 1;
    }

    // Sort outgoing edges deterministically by descending support then base.
    for edges in adj.values_mut() {
        edges.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
    }

    let mut sources: Vec<Vec<u8>> = Vec::new();
    let mut sinks: BTreeSet<Vec<u8>> = BTreeSet::new();
    for n in &nodes {
        let ind = in_deg.get(n).copied().unwrap_or(0);
        let outd = adj.get(n).map(|v| v.len()).unwrap_or(0);
        if ind == 0 {
            sources.push(n.clone());
        }
        if outd == 0 {
            sinks.insert(n.clone());
        }
    }
    if sources.is_empty() {
        if let Some(first) = nodes.iter().next() {
            sources.push(first.clone());
        }
    }

    let mut paths: Vec<AssembledHaplotype> = Vec::new();
    let max_expanded = max_haplotypes.saturating_mul(16).max(64);
    let max_depth = 1024_usize;

    for src in &sources {
        let mut cur_seq = src.clone();
        let mut visited: BTreeSet<Vec<u8>> = BTreeSet::new();
        visited.insert(src.clone());
        dfs_paths(
            src,
            &adj,
            &sinks,
            &mut visited,
            &mut cur_seq,
            0,
            usize::MAX,
            0,
            max_depth,
            max_expanded,
            &mut paths,
        );
        if paths.len() >= max_expanded {
            break;
        }
    }

    paths.sort_by(|a, b| {
        b.total_support
            .cmp(&a.total_support)
            .then_with(|| b.min_support.cmp(&a.min_support))
            .then_with(|| a.sequence.cmp(&b.sequence))
    });
    paths.dedup_by(|a, b| a.sequence == b.sequence);
    paths.truncate(max_haplotypes);

    Ok(AssemblyReport {
        num_reads: reads.len(),
        k,
        min_support,
        num_nodes: nodes.len(),
        num_edges,
        num_pruned_edges: num_pruned,
        num_sources: sources.len(),
        num_sinks: sinks.len(),
        haplotypes: paths,
    })
}

#[allow(clippy::too_many_arguments)]
fn dfs_paths(
    u: &[u8],
    adj: &AdjMap,
    sinks: &BTreeSet<Vec<u8>>,
    visited: &mut BTreeSet<Vec<u8>>,
    cur_seq: &mut Vec<u8>,
    total_sup: usize,
    min_sup: usize,
    depth: usize,
    max_depth: usize,
    max_paths: usize,
    out: &mut Vec<AssembledHaplotype>,
) {
    if out.len() >= max_paths {
        return;
    }
    if sinks.contains(u) || depth >= max_depth {
        if depth > 0 {
            let seq = String::from_utf8_lossy(cur_seq).into_owned();
            let length = cur_seq.len();
            out.push(AssembledHaplotype {
                sequence: seq,
                total_support: total_sup,
                min_support: if min_sup == usize::MAX { 0 } else { min_sup },
                length,
            });
        }
        return;
    }
    if let Some(edges) = adj.get(u) {
        let mut extended = false;
        for (v, base, count) in edges {
            if visited.contains(v) {
                continue;
            }
            extended = true;
            visited.insert(v.clone());
            cur_seq.push(*base);
            dfs_paths(
                v,
                adj,
                sinks,
                visited,
                cur_seq,
                total_sup + *count,
                min_sup.min(*count),
                depth + 1,
                max_depth,
                max_paths,
                out,
            );
            cur_seq.pop();
            visited.remove(v);
            if out.len() >= max_paths {
                return;
            }
        }
        if !extended && depth > 0 {
            let seq = String::from_utf8_lossy(cur_seq).into_owned();
            let length = cur_seq.len();
            out.push(AssembledHaplotype {
                sequence: seq,
                total_support: total_sup,
                min_support: if min_sup == usize::MAX { 0 } else { min_sup },
                length,
            });
        }
    }
}

/// Generates a synthetic heterozygous SNP + 3bp deletion active-region read pile.
pub fn synthetic_active_region_reads(seed: u64) -> (Vec<Vec<u8>>, String, String) {
    let mut rng = SplitMix64::new(seed);
    let mut ref_seq = Vec::with_capacity(96);
    for _ in 0..96 {
        ref_seq.push(rng.next_base());
    }
    // Create alt allele with a SNP at pos 32 and a 3 bp deletion at pos 58..61.
    let mut alt_seq = ref_seq.clone();
    alt_seq[32] = match ref_seq[32] {
        b'A' => b'G',
        b'C' => b'T',
        b'G' => b'A',
        _ => b'C',
    };
    alt_seq.drain(58..61);

    let mut reads = Vec::new();
    for _ in 0..16 {
        reads.push(ref_seq.clone());
        reads.push(alt_seq.clone());
    }
    // Add one singleton sequencing error read to verify pruning removes it.
    let mut err_read = ref_seq.clone();
    err_read[48] = match ref_seq[48] {
        b'A' => b'T',
        b'T' => b'G',
        b'G' => b'C',
        _ => b'A',
    };
    reads.push(err_read);

    (
        reads,
        String::from_utf8(ref_seq).unwrap(),
        String::from_utf8(alt_seq).unwrap(),
    )
}
