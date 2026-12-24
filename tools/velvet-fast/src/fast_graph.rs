//! Compact flat open-addressing k-mer graph + Velvet-style node-disjoint unitig graph.
//! Eliminates HashMap thrashing during tip clipping, Tour Bus bubble merging, and re-compaction.

use crate::assembly::{AssemblyResult, Unitig, VelvetgOpts};
use crate::graph::FlatKmer;
use crate::kmer::{canonicalize, comp_base, decode_kmer_codes, kmer_mask, revcomp_u64, splitmix64, step_fwd};
use crate::seqio::ReadSet;
use std::cmp::Reverse;
use std::collections::BTreeMap;

const EMPTY: u32 = u32::MAX;

/// Flat power-of-2 indexed k-mer table loaded straight from sorted `FlatKmer` records.
pub struct FlatKmerIndex {
    pub k: u32,
    pub keys: Vec<u64>,
    pub counts: Vec<u32>,
    /// 8 packed saturating `u8` edge counts per k-mer (bytes 0..4 fwd, 4..8 rev).
    pub edges: Vec<u64>,
    ht: Vec<u32>,
    ht_mask: usize,
}

impl FlatKmerIndex {
    pub fn from_sorted_flat(k: u32, recs: &[FlatKmer]) -> Self {
        let n = recs.len();
        let mut keys = Vec::with_capacity(n);
        let mut counts = Vec::with_capacity(n);
        let mut edges = Vec::with_capacity(n);
        for r in recs {
            keys.push(r.key);
            counts.push(r.entry.count);
            edges.push(u64::from_le_bytes(r.entry.edge_cov));
        }
        let mut cap = 16usize;
        while cap < n.saturating_mul(2) {
            cap <<= 1;
        }
        let mut ht = vec![EMPTY; cap];
        let ht_mask = cap - 1;
        for (i, &key) in keys.iter().enumerate() {
            let mut slot = (splitmix64(key) as usize) & ht_mask;
            while ht[slot] != EMPTY {
                slot = (slot + 1) & ht_mask;
            }
            ht[slot] = i as u32;
        }
        Self {
            k,
            keys,
            counts,
            edges,
            ht,
            ht_mask,
        }
    }

    #[inline(always)]
    pub fn find(&self, key: u64) -> Option<u32> {
        let mut slot = (splitmix64(key) as usize) & self.ht_mask;
        loop {
            let idx = self.ht[slot];
            if idx == EMPTY {
                return None;
            }
            if self.keys[idx as usize] == key {
                return Some(idx);
            }
            slot = (slot + 1) & self.ht_mask;
        }
    }

    #[inline(always)]
    fn out_mask(&self, idx: usize, is_fwd: bool) -> u8 {
        let e = if is_fwd {
            self.edges[idx] as u32
        } else {
            (self.edges[idx] >> 32) as u32
        };
        let mut m = 0u8;
        if (e & 0x0000_00FF) != 0 { m |= 1; }
        if (e & 0x0000_FF00) != 0 { m |= 2; }
        if (e & 0x00FF_0000) != 0 { m |= 4; }
        if (e & 0xFF00_0000) != 0 { m |= 8; }
        m
    }

    #[inline(always)]
    fn out_bases(&self, idx: usize, is_fwd: bool) -> (u8, [u8; 4]) {
        let e = if is_fwd {
            self.edges[idx] as u32
        } else {
            (self.edges[idx] >> 32) as u32
        };
        let mut n = 0u8;
        let mut b = [0u8; 4];
        if (e & 0x0000_00FF) != 0 { b[n as usize] = 0; n += 1; }
        if (e & 0x0000_FF00) != 0 { b[n as usize] = 1; n += 1; }
        if (e & 0x00FF_0000) != 0 { b[n as usize] = 2; n += 1; }
        if (e & 0xFF00_0000) != 0 { b[n as usize] = 3; n += 1; }
        (n, b)
    }

    #[inline(always)]
    fn deg(&self, idx: usize, is_fwd: bool) -> u8 {
        self.out_mask(idx, is_fwd).count_ones() as u8
    }

    #[inline(always)]
    fn first_base(&self, idx: usize, is_fwd: bool) -> u8 {
        let e = if is_fwd {
            self.edges[idx] as u32
        } else {
            (self.edges[idx] >> 32) as u32
        };
        if (e & 0x0000_00FF) != 0 { return 0; }
        if (e & 0x0000_FF00) != 0 { return 1; }
        if (e & 0x00FF_0000) != 0 { return 2; }
        3
    }

    /// Prunes singleton noise edges (count 1) when a sibling edge has strong support.
    #[allow(dead_code)]
    fn prune_error_edges(&mut self, min_edge_cov: u8) {
        if min_edge_cov <= 1 {
            return;
        }
        let k = self.k;
        let mask = kmer_mask(k);
        let n = self.keys.len();
        let mut to_clear: Vec<(u32, bool, u8)> = Vec::new();
        for idx in 0..n {
            let e64 = self.edges[idx];
            if e64 == 0 { continue; }
            for is_fwd in [true, false] {
                let w = if is_fwd { e64 as u32 } else { (e64 >> 32) as u32 };
                let c0 = (w & 0xFF) as u8;
                let c1 = ((w >> 8) & 0xFF) as u8;
                let c2 = ((w >> 16) & 0xFF) as u8;
                let c3 = ((w >> 24) & 0xFF) as u8;
                let cs = [c0, c1, c2, c3];
                let deg = (c0 > 0) as u8 + (c1 > 0) as u8 + (c2 > 0) as u8 + (c3 > 0) as u8;
                if deg < 2 { continue; }
                let max_c = c0.max(c1).max(c2).max(c3);
                if max_c >= min_edge_cov.saturating_mul(2) {
                    for b in 0..4u8 {
                        let c = cs[b as usize];
                        if c > 0 && c < min_edge_cov {
                            to_clear.push((idx as u32, is_fwd, b));
                        }
                    }
                }
            }
        }
        for (idx, is_fwd, b) in to_clear {
            let shift = (if is_fwd { 0 } else { 32 }) + (b as usize) * 8;
            self.edges[idx as usize] &= !(0xFFu64 << shift);
            let (nk, nf, back_b) = step_fwd(self.keys[idx as usize], is_fwd, b, k, mask);
            if let Some(nidx) = self.find(nk) {
                let nshift = (if !nf { 0 } else { 32 }) + (back_b as usize) * 8;
                self.edges[nidx as usize] &= !(0xFFu64 << nshift);
            }
        }
    }
}

/// Directed endpoint reference in the bidirected unitig graph:
/// `(node_id, enter_from_5p)`:
/// - `fwd_out` stores edges leaving the 3' end of `node_id`, pointing to `(target, target_enter_5p)`.
/// - `rev_out` stores edges leaving the 5' end of `node_id` (i.e. 3' end of rc), pointing to `(target, target_enter_5p)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UEdge {
    to: u32,
    /// True if traversing this edge enters `to` at its 5' end (moving forward along `to.seq`).
    /// False if it enters `to` at its 3' end (moving backward along `rc(to.seq)`).
    to_fwd: bool,
}

#[derive(Clone, Debug)]
struct UNode {
    seq: Vec<u8>,
    cov_sum: u64,
    kmer_count: u64,
    alive: bool,
    fwd_out: Vec<UEdge>,
    rev_out: Vec<UEdge>,
}

impl UNode {
    #[inline(always)]
    fn mean_cov(&self) -> f64 {
        if self.kmer_count == 0 {
            0.0
        } else {
            self.cov_sum as f64 / self.kmer_count as f64
        }
    }

    #[inline(always)]
    fn out_edges(&self, fwd: bool) -> &[UEdge] {
        if fwd { &self.fwd_out } else { &self.rev_out }
    }

    #[inline(always)]
    fn out_edges_mut(&mut self, fwd: bool) -> &mut Vec<UEdge> {
        if fwd { &mut self.fwd_out } else { &mut self.rev_out }
    }
}

pub struct UnitigGraph {
    k: u32,
    nodes: Vec<UNode>,
}

impl UnitigGraph {
    /// Builds a node-disjoint bidirected unitig graph from `FlatKmerIndex` in O(N) time.
    /// Every k-mer belongs to EXACTLY ONE `UNode`, so `cov_sum` and `kmer_count` are never double-counted.
    pub fn from_flat_index(idx: &FlatKmerIndex) -> Self {
        let k = idx.k;
        let mask = kmer_mask(k);
        let n = idx.keys.len();

        let mut node_of = vec![EMPTY; n];
        let mut node_fwd = vec![true; n]; // orientation of canonical k-mer inside its UNode
        let mut nodes: Vec<UNode> = Vec::new();

        for start in 0..n {
            if node_of[start] != EMPTY {
                continue;
            }
            let in_d = idx.deg(start, false);
            let out_d = idx.deg(start, true);
            // Skip interior k-mers on pass 1 so maximal paths start at boundaries.
            if in_d == 1 && out_d == 1 {
                continue;
            }

            let uid = nodes.len() as u32;
            let mut kmer_seq: Vec<(u32, bool)> = Vec::new();
            kmer_seq.push((start as u32, true));
            node_of[start] = uid;
            node_fwd[start] = true;

            // Extend forward if out_d == 1 and successor has in_d == 1 and is unvisited.
            if out_d == 1 {
                let mut ck = start as u32;
                let mut cf = true;
                loop {
                    let b = idx.first_base(ck as usize, cf);
                    let (nkey, nf, _) = step_fwd(idx.keys[ck as usize], cf, b, k, mask);
                    let Some(ni) = idx.find(nkey) else { break };
                    if node_of[ni as usize] != EMPTY { break; }
                    if idx.deg(ni as usize, !nf) != 1 { break; }
                    node_of[ni as usize] = uid;
                    node_fwd[ni as usize] = nf;
                    kmer_seq.push((ni, nf));
                    ck = ni;
                    cf = nf;
                    if idx.deg(ck as usize, cf) != 1 { break; }
                }
            }

            // Extend backward if in_d == 1 and predecessor has out_d == 1 and is unvisited.
            let mut prefix: Vec<(u32, bool)> = Vec::new();
            if in_d == 1 {
                let mut ck = start as u32;
                let mut cf = false; // looking backwards from start
                loop {
                    let b = idx.first_base(ck as usize, cf);
                    let (nkey, nf, _) = step_fwd(idx.keys[ck as usize], cf, b, k, mask);
                    let Some(ni) = idx.find(nkey) else { break };
                    if node_of[ni as usize] != EMPTY { break; }
                    // Predecessor going forward is (ni, !nf); it must have out_d == 1.
                    if idx.deg(ni as usize, !nf) != 1 { break; }
                    node_of[ni as usize] = uid;
                    node_fwd[ni as usize] = !nf;
                    prefix.push((ni, !nf));
                    ck = ni;
                    cf = nf;
                    if idx.deg(ck as usize, cf) != 1 { break; }
                }
            }

            let mut full: Vec<(u32, bool)> = Vec::with_capacity(prefix.len() + kmer_seq.len());
            for item in prefix.into_iter().rev() {
                full.push(item);
            }
            full.extend_from_slice(&kmer_seq);

            let (first_i, first_f) = full[0];
            let first_kmer = if first_f {
                idx.keys[first_i as usize]
            } else {
                revcomp_u64(idx.keys[first_i as usize], k)
            };
            let mut seq = decode_kmer_codes(first_kmer, k);
            let mut cov_sum = idx.counts[first_i as usize] as u64;
            seq.reserve(full.len() - 1);
            for &(ki, kf) in &full[1..] {
                let km = if kf {
                    idx.keys[ki as usize]
                } else {
                    revcomp_u64(idx.keys[ki as usize], k)
                };
                seq.push((km & 3) as u8);
                cov_sum += idx.counts[ki as usize] as u64;
            }
            let kmer_count = full.len() as u64;
            nodes.push(UNode {
                seq,
                cov_sum,
                kmer_count,
                alive: true,
                fwd_out: Vec::new(),
                rev_out: Vec::new(),
            });
        }

        // Pass 2: pure isolated cycles where every k-mer has in_d == 1 && out_d == 1.
        for start in 0..n {
            if node_of[start] != EMPTY {
                continue;
            }
            let uid = nodes.len() as u32;
            let mut full: Vec<(u32, bool)> = Vec::new();
            let mut ck = start as u32;
            let mut cf = true;
            loop {
                if node_of[ck as usize] != EMPTY {
                    break;
                }
                node_of[ck as usize] = uid;
                node_fwd[ck as usize] = cf;
                full.push((ck, cf));
                if idx.deg(ck as usize, cf) != 1 {
                    break;
                }
                let b = idx.first_base(ck as usize, cf);
                let (nkey, nf, _) = step_fwd(idx.keys[ck as usize], cf, b, k, mask);
                let Some(ni) = idx.find(nkey) else { break };
                ck = ni;
                cf = nf;
            }
            if full.is_empty() {
                continue;
            }
            let (first_i, first_f) = full[0];
            let first_kmer = if first_f {
                idx.keys[first_i as usize]
            } else {
                revcomp_u64(idx.keys[first_i as usize], k)
            };
            let mut seq = decode_kmer_codes(first_kmer, k);
            let mut cov_sum = idx.counts[first_i as usize] as u64;
            for &(ki, kf) in &full[1..] {
                let km = if kf {
                    idx.keys[ki as usize]
                } else {
                    revcomp_u64(idx.keys[ki as usize], k)
                };
                seq.push((km & 3) as u8);
                cov_sum += idx.counts[ki as usize] as u64;
            }
            nodes.push(UNode {
                seq,
                cov_sum,
                kmer_count: full.len() as u64,
                alive: true,
                fwd_out: Vec::new(),
                rev_out: Vec::new(),
            });
        }

        // Helper to compute canonical k-mer at either end of a UNode.
        let ku = k as usize;
        let shift = 2 * (k - 1);
        let end_kmer = |seq: &[u8], at_3p: bool| -> (u64, bool) {
            let mut fwd = 0u64;
            let mut rc = 0u64;
            let slice = if at_3p { &seq[seq.len() - ku..] } else { &seq[..ku] };
            for &b in slice {
                fwd = ((fwd << 2) | b as u64) & mask;
                rc = (rc >> 2) | ((3u64 - b as u64) << shift);
            }
            canonicalize(fwd, rc)
        };

        // Wire symmetric bidirected adjacency edges between UNodes using their endpoint k-mers.
        for uid in 0..nodes.len() {
            let (end_k_fwd, end_f_fwd) = end_kmer(&nodes[uid].seq, true);
            let (end_k_rev, end_f_rev) = end_kmer(&nodes[uid].seq, false);

            for (at_fwd, ek, ef) in [(true, end_k_fwd, end_f_fwd), (false, end_k_rev, !end_f_rev)] {
                let Some(ki) = idx.find(ek) else { continue };
                let (deg, bases) = idx.out_bases(ki as usize, ef);
                for bi in 0..deg as usize {
                    let b = bases[bi];
                    let (nkey, nf, _) = step_fwd(ek, ef, b, k, mask);
                    let Some(ni) = idx.find(nkey) else { continue };
                    let to = node_of[ni as usize];
                    if to == EMPTY { continue; }
                    // We enter `to` moving in direction `nf` relative to canonical `nkey`.
                    // If `node_fwd[ni] == nf`, we move forward along `to.seq` (to_fwd = true).
                    let to_fwd = node_fwd[ni as usize] == nf;
                    let edge = UEdge { to, to_fwd };
                    let list = nodes[uid].out_edges_mut(at_fwd);
                    if !list.contains(&edge) {
                        list.push(edge);
                    }
                }
            }
        }

        // Sort adjacency lists deterministically.
        for nd in &mut nodes {
            nd.fwd_out.sort_by_key(|e| (e.to, e.to_fwd));
            nd.rev_out.sort_by_key(|e| (e.to, e.to_fwd));
        }

        Self { k, nodes }
    }

    #[inline]
    fn remove_edge_from(&mut self, from: u32, from_fwd: bool, target: UEdge) {
        self.nodes[from as usize]
            .out_edges_mut(from_fwd)
            .retain(|&e| e != target);
    }

    fn delete_node(&mut self, id: u32) {
        if !self.nodes[id as usize].alive {
            return;
        }
        self.nodes[id as usize].alive = false;
        let fwd_list = std::mem::take(&mut self.nodes[id as usize].fwd_out);
        let rev_list = std::mem::take(&mut self.nodes[id as usize].rev_out);
        for e in fwd_list {
            self.remove_edge_from(e.to, !e.to_fwd, UEdge { to: id, to_fwd: false });
        }
        for e in rev_list {
            self.remove_edge_from(e.to, !e.to_fwd, UEdge { to: id, to_fwd: true });
        }
    }

    /// Concatenates every maximal non-branching `u -> v` pair in-place.
    fn concatenate(&mut self) -> usize {
        let ku = self.k as usize;
        let mut merges = 0usize;
        let n = self.nodes.len();

        for u in 0..n {
            if !self.nodes[u].alive {
                continue;
            }
            for u_fwd in [true, false] {
                loop {
                    if !self.nodes[u].alive {
                        break;
                    }
                    let outs = self.nodes[u].out_edges(u_fwd);
                    if outs.len() != 1 {
                        break;
                    }
                    let edge = outs[0];
                    let v = edge.to as usize;
                    let v_fwd = edge.to_fwd;
                    if v == u || !self.nodes[v].alive {
                        break;
                    }
                    // `v` must have unique incoming edge back to `(u, !u_fwd)`.
                    let v_in = self.nodes[v].out_edges(!v_fwd);
                    if v_in.len() != 1 || v_in[0].to != u as u32 || v_in[0].to_fwd != !u_fwd {
                        break;
                    }

                    // Perform merge: absorb `v` into `u` at `u`'s `u_fwd` end.
                    let v_out = std::mem::take(&mut self.nodes[v].fwd_out);
                    let v_rev = std::mem::take(&mut self.nodes[v].rev_out);
                    let v_new_out = if v_fwd { v_out } else { v_rev };
                    let v_seq = std::mem::take(&mut self.nodes[v].seq);
                    let v_cov = self.nodes[v].cov_sum;
                    let v_km = self.nodes[v].kmer_count;
                    self.nodes[v].alive = false;

                    // Orient `v_seq` so its 5' end matches `u`'s `u_fwd` end.
                    let v_oriented: Vec<u8> = if v_fwd {
                        v_seq
                    } else {
                        v_seq.iter().rev().map(|&b| comp_base(b)).collect()
                    };
                    if v_oriented.len() < ku {
                        break;
                    }
                    let tail = &v_oriented[ku - 1..];

                    if u_fwd {
                        self.nodes[u].seq.extend_from_slice(tail);
                    } else {
                        // Prepend revcomp(tail) to u.seq.
                        let mut pre: Vec<u8> = tail.iter().rev().map(|&b| comp_base(b)).collect();
                        pre.extend_from_slice(&self.nodes[u].seq);
                        self.nodes[u].seq = pre;
                    }
                    self.nodes[u].cov_sum += v_cov;
                    self.nodes[u].kmer_count += v_km;

                    // Redirect `v`'s outgoing edges onto `u`'s `u_fwd` end.
                    self.nodes[u].out_edges_mut(u_fwd).clear();
                    for e2 in &v_new_out {
                        let back_old = UEdge { to: v as u32, to_fwd: !v_fwd };
                        let back_new = UEdge { to: u as u32, to_fwd: !u_fwd };
                        let mut target = *e2;
                        if target.to == v as u32 {
                            // Self-loop on v becomes self-loop on u.
                            target = UEdge { to: u as u32, to_fwd: if target.to_fwd == v_fwd { u_fwd } else { !u_fwd } };
                        } else {
                            let adj = self.nodes[target.to as usize].out_edges_mut(!target.to_fwd);
                            for ae in adj.iter_mut() {
                                if *ae == back_old {
                                    *ae = back_new;
                                }
                            }
                            adj.sort_by_key(|e| (e.to, e.to_fwd));
                            adj.dedup();
                        }
                        let ulist = self.nodes[u].out_edges_mut(u_fwd);
                        if !ulist.contains(&target) {
                            ulist.push(target);
                        }
                    }
                    self.nodes[u].out_edges_mut(u_fwd).sort_by_key(|e| (e.to, e.to_fwd));
                    merges += 1;
                }
            }
        }
        merges
    }

    /// Clips dead-end tips of length `<= max_tip_len` attached to forks with a stronger sibling.
    fn clip_tips(&mut self, max_tip_len: usize) -> usize {
        let mut clipped = 0usize;
        let mut to_del: Vec<u32> = Vec::new();
        for u in 0..self.nodes.len() {
            let nd = &self.nodes[u];
            if !nd.alive || nd.seq.len() > max_tip_len {
                continue;
            }
            let f_deg = nd.fwd_out.len();
            let r_deg = nd.rev_out.len();
            let attach = if f_deg == 0 && r_deg == 1 {
                Some(nd.rev_out[0])
            } else if r_deg == 0 && f_deg == 1 {
                Some(nd.fwd_out[0])
            } else {
                None
            };
            let Some(edge) = attach else { continue };
            let parent = &self.nodes[edge.to as usize];
            if !parent.alive {
                continue;
            }
            let siblings = parent.out_edges(!edge.to_fwd);
            if siblings.len() < 2 {
                continue;
            }
            // Only clip if there is a strictly longer or higher-coverage sibling leaving the fork.
            let my_len = nd.seq.len();
            let my_cov = nd.mean_cov();
            let has_better = siblings.iter().any(|s| {
                if s.to == u as u32 {
                    return false;
                }
                let sn = &self.nodes[s.to as usize];
                sn.alive && (sn.seq.len() > my_len || sn.mean_cov() > my_cov * 1.1)
            });
            if has_better {
                to_del.push(u as u32);
            }
        }
        for id in to_del {
            if self.nodes[id as usize].alive {
                self.delete_node(id);
                clipped += 1;
            }
        }
        clipped
    }

    /// Merges simple Tour Bus bubbles: two sibling unitigs sharing `(from, to)` endpoints.
    fn merge_bubbles(&mut self, max_branch_len: usize, max_divergence: f64, max_gap_count: usize) -> usize {
        let mut merged = 0usize;
        let ku = self.k as usize;
        for f in 0..self.nodes.len() {
            if !self.nodes[f].alive {
                continue;
            }
            for f_fwd in [true, false] {
                let outs = self.nodes[f].out_edges(f_fwd).to_vec();
                if outs.len() < 2 {
                    continue;
                }
                for i in 0..outs.len() {
                    let a_e = outs[i];
                    if !self.nodes[a_e.to as usize].alive { continue; }
                    if self.nodes[a_e.to as usize].seq.len() > max_branch_len + ku { continue; }
                    let a_next = self.nodes[a_e.to as usize].out_edges(a_e.to_fwd);
                    if a_next.len() != 1 { continue; }
                    let a_in = self.nodes[a_e.to as usize].out_edges(!a_e.to_fwd);
                    if a_in.len() != 1 { continue; }
                    let target = a_next[0];

                    for j in (i + 1)..outs.len() {
                        let b_e = outs[j];
                        if b_e.to == a_e.to || !self.nodes[b_e.to as usize].alive { continue; }
                        if self.nodes[b_e.to as usize].seq.len() > max_branch_len + ku { continue; }
                        let b_next = self.nodes[b_e.to as usize].out_edges(b_e.to_fwd);
                        if b_next.len() != 1 || b_next[0] != target { continue; }
                        let b_in = self.nodes[b_e.to as usize].out_edges(!b_e.to_fwd);
                        if b_in.len() != 1 { continue; }

                        let sa = &self.nodes[a_e.to as usize].seq;
                        let sb = &self.nodes[b_e.to as usize].seq;
                        let len_diff = sa.len().abs_diff(sb.len());
                        if len_diff > max_gap_count { continue; }
                        let min_l = sa.len().min(sb.len());
                        let max_l = sa.len().max(sb.len()).max(1);
                        let mut mism = len_diff;
                        for p in 0..min_l {
                            let ba = if a_e.to_fwd { sa[p] } else { comp_base(sa[sa.len() - 1 - p]) };
                            let bb = if b_e.to_fwd { sb[p] } else { comp_base(sb[sb.len() - 1 - p]) };
                            if ba != bb { mism += 1; }
                        }
                        if (mism as f64) / (max_l as f64) > max_divergence { continue; }

                        let ca = self.nodes[a_e.to as usize].cov_sum;
                        let cb = self.nodes[b_e.to as usize].cov_sum;
                        let (win, lose) = if ca >= cb { (a_e.to, b_e.to) } else { (b_e.to, a_e.to) };
                        let lose_cov = self.nodes[lose as usize].cov_sum;
                        self.nodes[win as usize].cov_sum += lose_cov;
                        self.delete_node(lose);
                        merged += 1;
                    }
                }
            }
        }
        merged
    }

    /// Exact Velvet-style length-weighted median coverage over alive unitigs.
    fn weighted_median_exp_cov(&self) -> f64 {
        let mut items: Vec<(f64, u64)> = self
            .nodes
            .iter()
            .filter(|n| n.alive && n.kmer_count >= 1)
            .map(|n| (n.mean_cov(), n.kmer_count))
            .collect();
        if items.is_empty() {
            return 1.0;
        }
        // Prefer long unique-ish nodes when enough exist (matching Velvet's estimator).
        let long_weight: u64 = items.iter().filter(|(_, w)| *w >= 50).map(|(_, w)| *w).sum();
        if long_weight >= 10_000 {
            items.retain(|(_, w)| *w >= 50);
        } else {
            let med_weight: u64 = items.iter().filter(|(_, w)| *w >= 10).map(|(_, w)| *w).sum();
            if med_weight >= 1_000 {
                items.retain(|(_, w)| *w >= 10);
            }
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total_w: u64 = items.iter().map(|(_, w)| *w).sum();
        let half = total_w / 2;
        let mut acc = 0u64;
        for (cov, w) in items {
            acc += w;
            if acc >= half {
                return cov;
            }
        }
        1.0
    }

    fn export_unitigs(&self) -> Vec<Unitig> {
        self.nodes
            .iter()
            .filter(|n| n.alive)
            .map(|n| Unitig {
                seq: n.seq.clone(),
                cov_sum: n.cov_sum,
                kmer_count: n.kmer_count as usize,
                in_deg: n.rev_out.len().min(255) as u8,
                out_deg: n.fwd_out.len().min(255) as u8,
            })
            .collect()
    }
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

/// Fast deterministic paired-end scaffolding on the final long contigs.
fn scaffold_paired_end_fast(
    contigs: Vec<Unitig>,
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

    let mut anchor: crate::fast_hash::FxHashMap<u64, Option<(usize, usize, bool)>> =
        crate::fast_hash::FxHashMap::default();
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
            if re - rs < ku { continue; }
            let mut fwd = 0u64;
            let mut rc = 0u64;
            let mut valid = 0usize;
            for pos in rs..re {
                let b = c.seq[pos];
                if b > 3 {
                    valid = 0; fwd = 0; rc = 0; continue;
                }
                fwd = ((fwd << 2) | b as u64) & mask;
                rc = (rc >> 2) | ((3u64 - b as u64) << shift);
                valid += 1;
                if valid >= ku {
                    let (key, is_fwd) = canonicalize(fwd, rc);
                    let start_pos = pos + 1 - ku;
                    anchor
                        .entry(key)
                        .and_modify(|v| { if v.is_some() { *v = None; } })
                        .or_insert(Some((cidx, start_pos, is_fwd)));
                }
            }
        }
    }

    let map_read = |seq: &[u8]| -> Option<(usize, usize, bool)> {
        if seq.len() < ku { return None; }
        let mut fwd = 0u64;
        let mut rc = 0u64;
        let mut valid = 0usize;
        for (i, &b) in seq.iter().enumerate() {
            if b > 3 { valid = 0; fwd = 0; rc = 0; continue; }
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

    let mut strong: Vec<(usize, i64, (usize, bool), (usize, bool))> = links
        .into_iter()
        .filter(|(_, (cnt, _))| *cnt >= min_pair_count)
        .map(|((e1, e2), (cnt, gap_sum))| (cnt, gap_sum / cnt as i64, e1, e2))
        .collect();
    strong.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)).then_with(|| a.3.cmp(&b.3)));

    // Build arbitrary-length scaffold chains (not capped at 2 contigs!).
    // Each chain holds an ordered list of `(contig_idx, forward_in_chain)` separated by `gap`.
    let n_c = contigs.len();
    let mut chain_of: Vec<usize> = (0..n_c).collect();
    let mut chains: Vec<Vec<(usize, bool, usize)>> = (0..n_c)
        .map(|id| vec![(id, true, 0usize)])
        .collect();
    let mut joins = 0usize;

    // `orient_of[c]` is whether contig `c` is currently oriented forward inside its chain.
    let mut orient_of: Vec<bool> = vec![true; n_c];
    let mut used_end = crate::fast_hash::FxHashSet::default();

    for (_cnt, gap, (c1, f1), (c2, f2)) in strong {
        let ch1 = chain_of[c1];
        let ch2 = chain_of[c2];
        if ch1 == ch2 { continue; }
        if used_end.contains(&(c1, f1)) || used_end.contains(&(c2, f2)) { continue; }

        // Only join chain endpoints.
        let ch1_len = chains[ch1].len();
        let is_c1_head = chains[ch1][0].0 == c1;
        let is_c1_tail = chains[ch1][ch1_len - 1].0 == c1;
        let ch2_len = chains[ch2].len();
        let is_c2_head = chains[ch2][0].0 == c2;
        let is_c2_tail = chains[ch2][ch2_len - 1].0 == c2;
        if !(is_c1_head || is_c1_tail) || !(is_c2_head || is_c2_tail) {
            continue;
        }

        // Desired orientation: c1 faces right (c1_want_fwd = f1), c2 faces left (c2_want_fwd = !f2).
        let c1_in_chain_end_right = orient_of[c1] == f1;
        if !c1_in_chain_end_right {
            // Reverse chain 1 so c1's outgoing end is on the right (tail).
            let mut rev = std::mem::take(&mut chains[ch1]);
            rev.reverse();
            for j in 0..rev.len() {
                rev[j].1 = !rev[j].1;
                orient_of[rev[j].0] = rev[j].1;
            }
            for j in (1..rev.len()).rev() {
                rev[j].2 = rev[j - 1].2;
            }
            rev[0].2 = 0;
            chains[ch1] = rev;
        }
        let c2_in_chain_start_left = orient_of[c2] == !f2;
        if !c2_in_chain_start_left {
            // Reverse chain 2 so c2's incoming end is on the left (head).
            let mut rev = std::mem::take(&mut chains[ch2]);
            rev.reverse();
            for j in 0..rev.len() {
                rev[j].1 = !rev[j].1;
                orient_of[rev[j].0] = rev[j].1;
            }
            for j in (1..rev.len()).rev() {
                rev[j].2 = rev[j - 1].2;
            }
            rev[0].2 = 0;
            chains[ch2] = rev;
        }

        // Double-check c1 is now at tail of ch1 and c2 is at head of ch2.
        if chains[ch1].last().map(|x| x.0) != Some(c1) || chains[ch2].first().map(|x| x.0) != Some(c2) {
            continue;
        }

        let n_gap = gap.clamp(10, 5000) as usize;
        let mut tail = std::mem::take(&mut chains[ch2]);
        tail[0].2 = n_gap;
        for &(cid, _, _) in &tail {
            chain_of[cid] = ch1;
        }
        chains[ch1].extend(tail);
        used_end.insert((c1, f1));
        used_end.insert((c2, f2));
        joins += 1;
    }

    let mut out = Vec::new();
    for ch in chains {
        if ch.is_empty() { continue; }
        if ch.len() == 1 {
            out.push(contigs[ch[0].0].clone());
            continue;
        }
        let mut seq = Vec::new();
        let mut cov_sum = 0u64;
        let mut kmer_count = 0usize;
        for (idx, (cid, fwd, gap_before)) in ch.into_iter().enumerate() {
            if idx > 0 && gap_before > 0 {
                seq.resize(seq.len() + gap_before, 4);
            }
            if fwd {
                seq.extend_from_slice(&contigs[cid].seq);
            } else {
                for &b in contigs[cid].seq.iter().rev() {
                    seq.push(comp_base(b));
                }
            }
            cov_sum += contigs[cid].cov_sum;
            kmer_count += contigs[cid].kmer_count;
        }
        out.push(Unitig {
            seq,
            cov_sum,
            kmer_count,
            in_deg: 0,
            out_deg: 0,
        });
    }
    (out, joins)
}

    /// Top-level fast assembly pipeline operating on the flat array-indexed unitig graph.
pub fn run_assembly_fast(
    k: u32,
    sorted_kmers: &[FlatKmer],
    reads: &ReadSet,
    opts: &VelvetgOpts,
) -> Result<AssemblyResult, String> {
    let fidx = FlatKmerIndex::from_sorted_flat(k, sorted_kmers);
    let mut ug = UnitigGraph::from_flat_index(&fidx);
    // Drop the flat k-mer index immediately to halve peak RSS before scaffolding.
    drop(fidx);

    let max_tip_len = (2 * k as usize).max(32);
    let mut tips_clipped = 0usize;
    let mut bubbles_merged = 0usize;

    // Fast iterative unitig-level tip clipping + bubble merging + concatenation.
    for _ in 0..8 {
        let t = ug.clip_tips(max_tip_len);
        let b = ug.merge_bubbles(opts.max_branch_length, opts.max_divergence, opts.max_gap_count);
        let m = ug.concatenate();
        tips_clipped += t;
        bubbles_merged += b;
        if t == 0 && b == 0 && m == 0 {
            break;
        }
    }

    let exp_cov_est = ug.weighted_median_exp_cov();
    let exp_cov = if opts.exp_cov_auto {
        Some(exp_cov_est)
    } else {
        opts.exp_cov
    };
    let cov_cutoff_used = if opts.cov_cutoff_auto {
        let base = exp_cov.unwrap_or(exp_cov_est);
        Some(base * 0.5)
    } else {
        opts.cov_cutoff
    };

    // Apply coverage cutoff and max_coverage filters, then re-concatenate cleanly!
    if cov_cutoff_used.is_some() || opts.max_coverage.is_some() {
        let mut to_del: Vec<u32> = Vec::new();
        for (i, nd) in ug.nodes.iter().enumerate() {
            if !nd.alive { continue; }
            let c = nd.mean_cov();
            let drop = cov_cutoff_used.map(|mc| c < mc).unwrap_or(false)
                || opts.max_coverage.map(|xc| c > xc).unwrap_or(false);
            if drop {
                to_del.push(i as u32);
            }
        }
        for id in to_del {
            ug.delete_node(id);
        }
        // Heal newly exposed dead-end tips, bubbles, and linear chains after coverage filtering.
        for _ in 0..4 {
            let t = ug.clip_tips(max_tip_len);
            let b = ug.merge_bubbles(opts.max_branch_length, opts.max_divergence, opts.max_gap_count);
            let m = ug.concatenate();
            tips_clipped += t;
            bubbles_merged += b;
            if t == 0 && b == 0 && m == 0 {
                break;
            }
        }
    }

    let mut unitigs = ug.export_unitigs();
    let min_len = opts.min_contig_lgth.unwrap_or((2 * k) as usize);

    let mut scaffold_joins = 0usize;
    if opts.scaffolding {
        if let Some(ins_len) = opts.ins_length {
            if ins_len > 0 && reads.is_mate2.iter().any(|&m| m) {
                let sd = opts.ins_length_sd.unwrap_or((ins_len / 10).max(10));
                let (s_out, joins) = scaffold_paired_end_fast(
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
