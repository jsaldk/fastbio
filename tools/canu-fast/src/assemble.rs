use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::cli::SimdMode;
use crate::overlap::Overlap;
use crate::seq::{decode_seq, revcomp, Read};

#[derive(Clone, Copy, Debug)]
struct Edge {
    from: usize, // node id = 2*read + ori (0=fwd, 1=rc)
    to: usize,
    ovl_len: u32,
    ext_len: u32, // bases added from `to` after overlap
    removed: bool,
}

#[derive(Clone, Debug)]
pub struct Unitig {
    pub id: String,
    pub seq: Vec<u8>,
    pub num_reads: usize,
    pub start_node: usize,
    pub end_node: usize,
}

#[derive(Clone, Debug)]
pub struct GfaLink {
    pub from: String,
    pub from_ori: char,
    pub to: String,
    pub to_ori: char,
    pub overlap_bp: u32,
}

pub struct AssemblyResult {
    pub unitigs: Vec<Unitig>,
    pub contigs: Vec<Read>,
    pub links: Vec<GfaLink>,
    pub num_contained: usize,
    pub num_edges_raw: usize,
    pub num_edges_reduced: usize,
}

/// Bidirected string-graph assembly with containment removal, Myers transitive
/// reduction, tip pruning, and unitig compaction.
pub fn assemble_reads(
    reads: &[Read],
    overlaps: &[Overlap],
    max_overhang: u32,
    simd_mode: SimdMode,
) -> AssemblyResult {
    let n = reads.len();
    if n == 0 {
        return AssemblyResult {
            unitigs: Vec::new(),
            contigs: Vec::new(),
            links: Vec::new(),
            num_contained: 0,
            num_edges_raw: 0,
            num_edges_reduced: 0,
        };
    }

    // 1. Identify contained reads.
    let mut contained = vec![false; n];
    for ovl in overlaps {
        let a = ovl.a as usize;
        let b = ovl.b as usize;
        let a_left = ovl.a_bgn;
        let a_right = ovl.a_len.saturating_sub(ovl.a_end);
        let b_left = ovl.b_bgn;
        let b_right = ovl.b_len.saturating_sub(ovl.b_end);

        let a_in_b = a_left <= max_overhang && a_right <= max_overhang;
        let b_in_a = b_left <= max_overhang && b_right <= max_overhang;
        if a_in_b && b_in_a {
            // Tie-break deterministically by length then id.
            if ovl.a_len < ovl.b_len || (ovl.a_len == ovl.b_len && a > b) {
                contained[a] = true;
            } else {
                contained[b] = true;
            }
        } else if a_in_b {
            contained[a] = true;
        } else if b_in_a {
            contained[b] = true;
        }
    }
    let num_contained = contained.iter().filter(|&&c| c).count();

    // 2. Build directed string-graph edges from dovetail overlaps between non-contained reads.
    // Node `2*r` = read r forward (5'->3'); Node `2*r + 1` = read r revcomp (3'->5').
    let mut best_edge: HashMap<(usize, usize), Edge> = HashMap::new();
    let add_edge = |map: &mut HashMap<(usize, usize), Edge>, u: usize, v: usize, ovl_len: u32, ext_len: u32| {
        if u == v || ext_len == 0 {
            return;
        }
        let e = Edge {
            from: u,
            to: v,
            ovl_len,
            ext_len,
            removed: false,
        };
        map.entry((u, v))
            .and_modify(|cur| {
                if e.ovl_len > cur.ovl_len {
                    *cur = e;
                }
            })
            .or_insert(e);
    };

    for ovl in overlaps {
        let a = ovl.a as usize;
        let b = ovl.b as usize;
        if contained[a] || contained[b] {
            continue;
        }
        let a_left = ovl.a_bgn;
        let a_right = ovl.a_len.saturating_sub(ovl.a_end);
        let b_left = ovl.b_bgn;
        let b_right = ovl.b_len.saturating_sub(ovl.b_end);
        let ovl_len = ovl.overlap_len();
        if ovl_len < 100 {
            continue;
        }

        if ovl.same_strand {
            // a suffix -> b prefix
            if a_right <= max_overhang && b_left <= max_overhang && b_right > max_overhang / 4 {
                add_edge(&mut best_edge, 2 * a, 2 * b, ovl_len, b_right);
                add_edge(&mut best_edge, 2 * b + 1, 2 * a + 1, ovl_len, a_left);
            }
            // b suffix -> a prefix
            if b_right <= max_overhang && a_left <= max_overhang && a_right > max_overhang / 4 {
                add_edge(&mut best_edge, 2 * b, 2 * a, ovl_len, a_right);
                add_edge(&mut best_edge, 2 * a + 1, 2 * b + 1, ovl_len, b_left);
            }
        } else {
            // a suffix -> rc(b) prefix  (i.e. b right end aligns to a suffix)
            if a_right <= max_overhang && b_right <= max_overhang && b_left > max_overhang / 4 {
                add_edge(&mut best_edge, 2 * a, 2 * b + 1, ovl_len, b_left);
                add_edge(&mut best_edge, 2 * b, 2 * a + 1, ovl_len, a_left);
            }
            // rc(b) suffix -> a prefix (i.e. b left end aligns to a prefix)
            if b_left <= max_overhang && a_left <= max_overhang && a_right > max_overhang / 4 {
                add_edge(&mut best_edge, 2 * b + 1, 2 * a, ovl_len, a_right);
                add_edge(&mut best_edge, 2 * a + 1, 2 * b, ovl_len, b_right);
            }
        }
    }

    let mut edges: Vec<Edge> = best_edge.into_values().collect();
    edges.sort_unstable_by_key(|e| (e.from, e.to));
    let num_edges_raw = edges.len();

    let num_nodes = 2 * n;
    let mut out_adj: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
    for (ei, e) in edges.iter().enumerate() {
        out_adj[e.from].push(ei);
    }
    for adj in &mut out_adj {
        adj.sort_unstable_by_key(|&ei| edges[ei].ext_len);
    }

    // 3. Myers transitive edge reduction.
    let mut mark_removed = vec![false; edges.len()];
    for u in 0..num_nodes {
        if out_adj[u].len() < 2 {
            continue;
        }
        let max_len = out_adj[u].iter().map(|&ei| edges[ei].ext_len).max().unwrap_or(0);
        let limit = max_len.saturating_add(max_len / 5 + 200);
        let mut reachable: HashMap<usize, u32> = HashMap::new();
        for &ei in &out_adj[u] {
            let e = &edges[ei];
            reachable.insert(e.to, e.ext_len);
        }
        for &ei in &out_adj[u] {
            let v = edges[ei].to;
            let d1 = edges[ei].ext_len;
            for &ej in &out_adj[v] {
                let e2 = &edges[ej];
                let d2 = d1.saturating_add(e2.ext_len);
                if d2 <= limit && reachable.contains_key(&e2.to) {
                    // Find direct edge u -> e2.to and mark transitive.
                    for &ek in &out_adj[u] {
                        if edges[ek].to == e2.to && !mark_removed[ek] {
                            mark_removed[ek] = true;
                        }
                    }
                }
            }
        }
    }
    for (ei, rm) in mark_removed.into_iter().enumerate() {
        if rm {
            edges[ei].removed = true;
        }
    }

    // 4. Tip pruning: drop dead-end edges (length 1) when an alternative branch exists.
    let (mut active_out, mut active_in) = rebuild_adj(num_nodes, &edges);
    let mut tip_rm: Vec<usize> = Vec::new();
    for (ei, e) in edges.iter().enumerate() {
        if e.removed {
            continue;
        }
        if active_out[e.from].len() >= 2 && active_out[e.to].is_empty() && active_in[e.to].len() == 1 {
            tip_rm.push(ei);
        }
    }
    for ei in tip_rm {
        edges[ei].removed = true;
        let rc_pair = (ei_rev(edges[ei].to), ei_rev(edges[ei].from));
        for e2 in &mut edges {
            if e2.from == rc_pair.0 && e2.to == rc_pair.1 {
                e2.removed = true;
            }
        }
    }

    (active_out, active_in) = rebuild_adj(num_nodes, &edges);
    let num_edges_reduced = edges.iter().filter(|e| !e.removed).count();

    // 5. Compact non-branching paths into canonical unitigs.
    let mut visited_read = vec![false; n];
    let mut unitigs: Vec<Unitig> = Vec::new();
    let mut node_to_unitig_start: HashMap<usize, usize> = HashMap::new();
    let mut node_to_unitig_end: HashMap<usize, usize> = HashMap::new();

    // Start from branching/terminal nodes AND nodes right after a branch (in=1, prev out>1).
    let mut order: Vec<usize> = (0..num_nodes)
        .filter(|&u| !contained[u / 2])
        .collect();
    order.sort_unstable_by_key(|&u| {
        let prev_is_branch = active_in[u].len() == 1
            && active_out[edges[active_in[u][0]].from].len() != 1;
        let is_start = !(active_in[u].len() == 1 && active_out[u].len() == 1) || prev_is_branch;
        (!is_start, u)
    });

    for start in order {
        let sr = start / 2;
        if visited_read[sr] {
            continue;
        }
        let prev_is_branch = active_in[start].len() == 1
            && active_out[edges[active_in[start][0]].from].len() != 1;
        let is_unitig_start =
            !(active_in[start].len() == 1 && active_out[start].len() == 1) || prev_is_branch;
        if !is_unitig_start {
            // Walk backwards to check if this is part of a pure cycle.
            let mut cur = start;
            let mut seen = HashSet::new();
            let mut is_cycle = true;
            while active_in[cur].len() == 1 && active_out[cur].len() == 1 {
                if !seen.insert(cur) {
                    break;
                }
                let pe = active_in[cur][0];
                cur = edges[pe].from;
                if cur == start {
                    break;
                }
                if !(active_in[cur].len() == 1 && active_out[cur].len() == 1) {
                    is_cycle = false;
                    break;
                }
            }
            if !is_cycle {
                continue;
            }
        }

        let mut path_nodes = vec![start];
        let mut path_edges: Vec<Edge> = Vec::new();
        visited_read[sr] = true;

        let mut cur = start;
        loop {
            if active_out[cur].len() != 1 {
                break;
            }
            let ei = active_out[cur][0];
            let next = edges[ei].to;
            if active_in[next].len() != 1 {
                break;
            }
            let nr = next / 2;
            if visited_read[nr] {
                break;
            }
            visited_read[nr] = true;
            path_edges.push(edges[ei]);
            path_nodes.push(next);
            cur = next;
        }

        let seq = layout_path(reads, &path_nodes, &path_edges, simd_mode);
        let uid = unitigs.len();
        let u_name = format!("utg{:08}", uid + 1);
        node_to_unitig_start.insert(path_nodes[0], uid);
        node_to_unitig_end.insert(*path_nodes.last().unwrap(), uid);
        unitigs.push(Unitig {
            id: u_name,
            seq,
            num_reads: path_nodes.len(),
            start_node: path_nodes[0],
            end_node: *path_nodes.last().unwrap(),
        });
    }

    // Final sweep: guarantee every non-contained read is covered by a unitig/cycle.
    for r in 0..n {
        if contained[r] || visited_read[r] {
            continue;
        }
        let start = 2 * r;
        let mut path_nodes = vec![start];
        let mut path_edges: Vec<Edge> = Vec::new();
        visited_read[r] = true;
        let mut cur = start;
        loop {
            if active_out[cur].len() != 1 {
                break;
            }
            let ei = active_out[cur][0];
            let next = edges[ei].to;
            if active_in[next].len() != 1 || visited_read[next / 2] {
                break;
            }
            visited_read[next / 2] = true;
            path_edges.push(edges[ei]);
            path_nodes.push(next);
            cur = next;
        }
        let seq = layout_path(reads, &path_nodes, &path_edges, simd_mode);
        let uid = unitigs.len();
        let u_name = format!("utg{:08}", uid + 1);
        node_to_unitig_start.insert(path_nodes[0], uid);
        node_to_unitig_end.insert(*path_nodes.last().unwrap(), uid);
        unitigs.push(Unitig {
            id: u_name,
            seq,
            num_reads: path_nodes.len(),
            start_node: path_nodes[0],
            end_node: *path_nodes.last().unwrap(),
        });
    }

    // Sort unitigs by descending length and rename deterministically.
    unitigs.sort_unstable_by(|a, b| b.seq.len().cmp(&a.seq.len()).then_with(|| a.id.cmp(&b.id)));
    let mut old_to_new: HashMap<String, String> = HashMap::new();
    for (i, u) in unitigs.iter_mut().enumerate() {
        let new_id = format!("tig{:08}", i + 1);
        old_to_new.insert(u.id.clone(), new_id.clone());
        u.id = new_id;
    }

    // Rebuild endpoint maps after sorting.
    let mut end_map: HashMap<usize, (usize, char)> = HashMap::new();
    let mut start_map: HashMap<usize, (usize, char)> = HashMap::new();
    for (idx, u) in unitigs.iter().enumerate() {
        end_map.insert(u.end_node, (idx, '+'));
        end_map.insert(ei_rev(u.start_node), (idx, '-'));
        start_map.insert(u.start_node, (idx, '+'));
        start_map.insert(ei_rev(u.end_node), (idx, '-'));
    }

    // Build GFA1 links between unitigs using remaining graph edges.
    let mut links: Vec<GfaLink> = Vec::new();
    let mut seen_links: HashSet<(String, char, String, char)> = HashSet::new();
    for e in &edges {
        if e.removed {
            continue;
        }
        if let (Some(&(ui, uo)), Some(&(vi, vo))) = (end_map.get(&e.from), start_map.get(&e.to)) {
            if ui == vi && uo == vo {
                continue;
            }
            let key = (unitigs[ui].id.clone(), uo, unitigs[vi].id.clone(), vo);
            if seen_links.insert(key.clone()) {
                links.push(GfaLink {
                    from: key.0,
                    from_ori: key.1,
                    to: key.2,
                    to_ori: key.3,
                    overlap_bp: e.ovl_len,
                });
            }
        }
    }

    let contigs: Vec<Read> = unitigs
        .iter()
        .map(|u| Read {
            id: u.id.clone(),
            seq: u.seq.clone(),
        })
        .collect();

    AssemblyResult {
        unitigs,
        contigs,
        links,
        num_contained,
        num_edges_raw,
        num_edges_reduced,
    }
}

#[inline]
fn ei_rev(node: usize) -> usize {
    node ^ 1
}

fn rebuild_adj(num_nodes: usize, edges: &[Edge]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut out_adj = vec![Vec::new(); num_nodes];
    let mut in_adj = vec![Vec::new(); num_nodes];
    for (ei, e) in edges.iter().enumerate() {
        if !e.removed {
            out_adj[e.from].push(ei);
            in_adj[e.to].push(ei);
        }
    }
    (out_adj, in_adj)
}

fn oriented_seq(reads: &[Read], node: usize, simd_mode: SimdMode) -> Vec<u8> {
    let r = node / 2;
    let is_rc = (node & 1) == 1;
    if is_rc {
        revcomp(simd_mode, &reads[r].seq)
    } else {
        reads[r].seq.clone()
    }
}

fn layout_path(reads: &[Read], path_nodes: &[usize], path_edges: &[Edge], simd_mode: SimdMode) -> Vec<u8> {
    if path_nodes.is_empty() {
        return Vec::new();
    }
    let mut seq = oriented_seq(reads, path_nodes[0], simd_mode);
    for (i, e) in path_edges.iter().enumerate() {
        let next_seq = oriented_seq(reads, path_nodes[i + 1], simd_mode);
        let ext = (e.ext_len as usize).min(next_seq.len());
        let start = next_seq.len().saturating_sub(ext);
        seq.extend_from_slice(&next_seq[start..]);
    }
    seq
}

pub fn write_gfa(path: &Path, res: &AssemblyResult) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir failed '{}': {e}", parent.display()))?;
    }
    let f = File::create(path).map_err(|e| format!("create failed '{}': {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    writeln!(w, "H\tVN:Z:1.0").map_err(|e| format!("write error: {e}"))?;
    for u in &res.unitigs {
        let ascii = decode_seq(&u.seq);
        write!(w, "S\t{}\t", u.id).map_err(|e| format!("write error: {e}"))?;
        w.write_all(&ascii).map_err(|e| format!("write error: {e}"))?;
        writeln!(w, "\tLN:i:{}\tRC:i:{}", u.seq.len(), u.num_reads)
            .map_err(|e| format!("write error: {e}"))?;
    }
    for l in &res.links {
        writeln!(
            w,
            "L\t{}\t{}\t{}\t{}\t{}M",
            l.from, l.from_ori, l.to, l.to_ori, l.overlap_bp
        )
        .map_err(|e| format!("write error: {e}"))?;
    }
    w.flush().map_err(|e| format!("flush failed: {e}"))
}

pub fn compute_contiguity(seqs: &[Read]) -> (usize, u64, usize, usize) {
    let mut lens: Vec<usize> = seqs.iter().map(|r| r.len()).collect();
    lens.sort_unstable_by(|a, b| b.cmp(a));
    let total: u64 = lens.iter().map(|&l| l as u64).sum();
    let largest = lens.first().copied().unwrap_or(0);
    let half = (total + 1) / 2;
    let mut acc = 0u64;
    let mut n50 = 0usize;
    for &l in &lens {
        acc += l as u64;
        if acc >= half {
            n50 = l;
            break;
        }
    }
    (lens.len(), total, largest, n50)
}

/// Remove short contigs whose canonical 21-mers are >= `dup_thresh` (e.g. 0.90)
/// already represented in longer kept contigs. Deterministic by (len desc, id asc).
pub fn prune_redundant_contigs(contigs: Vec<Read>, dup_thresh: f64) -> Vec<Read> {
    if contigs.len() <= 1 {
        return contigs;
    }
    const K: usize = 21;
    let mask: u64 = (1u64 << (2 * K)) - 1;
    let shift: u32 = (2 * (K - 1)) as u32;

    let mut order: Vec<Read> = contigs;
    order.sort_unstable_by(|a, b| b.seq.len().cmp(&a.seq.len()).then_with(|| a.id.cmp(&b.id)));

    let mut seen: HashSet<u64> = HashSet::new();
    let mut kept: Vec<Read> = Vec::with_capacity(order.len());
    let mut kmers: Vec<u64> = Vec::new();

    for c in order {
        kmers.clear();
        let mut fwd: u64 = 0;
        let mut rev: u64 = 0;
        let mut run = 0usize;
        for &b in &c.seq {
            if b >= 4 {
                run = 0;
                fwd = 0;
                rev = 0;
                continue;
            }
            fwd = ((fwd << 2) | (b as u64)) & mask;
            rev = (rev >> 2) | (((3 - b) as u64) << shift);
            run += 1;
            if run >= K {
                kmers.push(if fwd <= rev { fwd } else { rev });
            }
        }
        if kmers.is_empty() {
            kept.push(c);
            continue;
        }
        kmers.sort_unstable();
        kmers.dedup();
        let hit = kmers.iter().filter(|h| seen.contains(h)).count();
        let frac = hit as f64 / kmers.len() as f64;
        if kept.is_empty() || frac < dup_thresh {
            for &h in &kmers {
                seen.insert(h);
            }
            kept.push(c);
        }
    }

    for (i, c) in kept.iter_mut().enumerate() {
        c.id = format!("tig{:08}", i + 1);
    }
    kept
}
