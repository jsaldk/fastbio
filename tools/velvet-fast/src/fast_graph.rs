//! Compact flat open-addressing k-mer graph + Velvet-style node-disjoint unitig graph
//! with Tour Bus bubble popping, read-guided & paired-end repeat unwinding, auto insert-size
//! estimation, and overlap-aware paired-end scaffolding.

use crate::assembly::{AssemblyResult, Unitig, VelvetgOpts};
use crate::fast_hash::{FxHashMap, FxHashSet};
use crate::graph::FlatKmer;
use crate::kmer::{canonicalize, comp_base, decode_kmer_codes, kmer_mask, revcomp_u64, splitmix64, step_fwd};
use crate::seqio::ReadSet;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::thread;

const EMPTY: u32 = u32::MAX;

/// Flat power-of-2 indexed k-mer table loaded straight from `.vidx` SoA arrays or sorted `FlatKmer`s.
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
    pub fn from_soa(k: u32, keys: Vec<u64>, counts: Vec<u32>, edges: Vec<u64>) -> Self {
        let n = keys.len();
        let target = n.saturating_add(n / 2).max(16);
        let cap = target.next_power_of_two();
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

    /// Fast median k-mer multiplicity over `count >= 2` k-mers (used to gate noise-edge pruning).
    fn estimate_kmer_median(&self) -> u32 {
        let mut hist = [0u64; 256];
        let mut total = 0u64;
        for &c in &self.counts {
            if c >= 2 {
                hist[c.min(255) as usize] += 1;
                total += 1;
            }
        }
        if total == 0 {
            return 1;
        }
        let half = total / 2;
        let mut acc = 0u64;
        for (c, &cnt) in hist.iter().enumerate() {
            acc += cnt;
            if acc >= half {
                return c as u32;
            }
        }
        1
    }

    /// Prunes singleton/noise edges (`c < min_edge_cov`) at forks with a strong sibling (`>= 2*min_edge_cov`).
    fn prune_error_edges(&mut self, min_edge_cov: u8) {
        if min_edge_cov <= 1 {
            return;
        }
        let k = self.k;
        let mask = kmer_mask(k);
        let n = self.keys.len();
        let strong_thresh = min_edge_cov.saturating_mul(2);
        let mut to_clear: Vec<(u32, bool, u8)> = Vec::new();
        for idx in 0..n {
            let e64 = self.edges[idx];
            if e64 == 0 {
                continue;
            }
            for is_fwd in [true, false] {
                let w = if is_fwd { e64 as u32 } else { (e64 >> 32) as u32 };
                let c0 = (w & 0xFF) as u8;
                let c1 = ((w >> 8) & 0xFF) as u8;
                let c2 = ((w >> 16) & 0xFF) as u8;
                let c3 = ((w >> 24) & 0xFF) as u8;
                let cs = [c0, c1, c2, c3];
                let deg = (c0 > 0) as u8 + (c1 > 0) as u8 + (c2 > 0) as u8 + (c3 > 0) as u8;
                if deg < 2 {
                    continue;
                }
                let max_c = c0.max(c1).max(c2).max(c3);
                if max_c >= strong_thresh {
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
        Self::from_soa(k, keys, counts, edges)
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UEdge {
    to: u32,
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

#[inline]
fn pack_oriented_kmer(seq: &[u8], k: u32, fwd: bool) -> u64 {
    let ku = k as usize;
    let mut v = 0u64;
    if fwd {
        for &b in &seq[..ku] {
            v = (v << 2) | (b as u64 & 3);
        }
    } else {
        for &b in seq[seq.len() - ku..].iter().rev() {
            v = (v << 2) | (comp_base(b) as u64);
        }
    }
    v
}

#[inline]
fn pack_end_kmer_leaving(seq: &[u8], k: u32, leave_3p: bool) -> u64 {
    let ku = k as usize;
    let mut v = 0u64;
    if leave_3p {
        for &b in &seq[seq.len() - ku..] {
            v = (v << 2) | (b as u64 & 3);
        }
    } else {
        for &b in seq[..ku].iter().rev() {
            v = (v << 2) | (comp_base(b) as u64);
        }
    }
    v
}

/// Banded Levenshtein edit distance returning `Some(edits)` if `<= max_edits`.
fn banded_edit_distance(a: &[u8], a_fwd: bool, b: &[u8], b_fwd: bool, max_edits: usize, max_gaps: usize) -> Option<usize> {
    let la = a.len();
    let lb = b.len();
    let diff = la.abs_diff(lb);
    if diff > max_gaps || diff > max_edits {
        return None;
    }
    if max_gaps == 0 {
        let mut mism = 0usize;
        for p in 0..la {
            let ca = if a_fwd { a[p] } else { comp_base(a[la - 1 - p]) };
            let cb = if b_fwd { b[p] } else { comp_base(b[lb - 1 - p]) };
            if ca != cb {
                mism += 1;
                if mism > max_edits {
                    return None;
                }
            }
        }
        return Some(mism);
    }

    let band = max_gaps.max(diff);
    let inf = max_edits + 1;
    let mut prev = vec![inf; lb + 1];
    let mut curr = vec![inf; lb + 1];
    for j in 0..=lb.min(band) {
        prev[j] = j;
    }
    for i in 1..=la {
        let ca = if a_fwd { a[i - 1] } else { comp_base(a[la - i]) };
        let j_lo = i.saturating_sub(band).max(1);
        let j_hi = (i + band).min(lb);
        curr[0] = if i <= band { i } else { inf };
        if j_lo > 1 {
            curr[j_lo - 1] = inf;
        }
        let mut row_min = curr[0];
        for j in j_lo..=j_hi {
            let cb = if b_fwd { b[j - 1] } else { comp_base(b[lb - j]) };
            let sub = prev[j - 1] + usize::from(ca != cb);
            let del = prev[j] + 1;
            let ins = curr[j - 1] + 1;
            let v = sub.min(del).min(ins);
            curr[j] = v;
            if v < row_min {
                row_min = v;
            }
        }
        if j_hi < lb {
            curr[j_hi + 1] = inf;
        }
        if row_min > max_edits {
            return None;
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let ans = prev[lb];
    if ans <= max_edits { Some(ans) } else { None }
}

/// Tiny L1/L2-resident 1-hash bloom prefilter (zero false negatives) to reject
/// non-matching k-mer probes before touching a larger hash table.
struct KmerBloom {
    bits: Vec<u64>,
    mask: usize,
}

impl KmerBloom {
    fn new(n_keys: usize, max_words: usize) -> Self {
        let words = ((n_keys * 2).next_power_of_two() / 64).clamp(64, max_words);
        Self {
            bits: vec![0u64; words],
            mask: (words * 64) - 1,
        }
    }

    #[inline(always)]
    fn insert(&mut self, key: u64) {
        let h = (splitmix64(key) as usize) & self.mask;
        self.bits[h >> 6] |= 1u64 << (h & 63);
    }

    #[inline(always)]
    fn may_contain(&self, key: u64) -> bool {
        let h = (splitmix64(key) as usize) & self.mask;
        (self.bits[h >> 6] & (1u64 << (h & 63))) != 0
    }
}

pub struct UnitigGraph {
    k: u32,
    nodes: Vec<UNode>,
}

impl UnitigGraph {
    pub fn from_flat_index(idx: &FlatKmerIndex) -> Self {
        let k = idx.k;
        let mask = kmer_mask(k);
        let n = idx.keys.len();

        let mut node_of = vec![EMPTY; n];
        let mut node_fwd = vec![true; n];
        let mut nodes: Vec<UNode> = Vec::new();

        for start in 0..n {
            if node_of[start] != EMPTY {
                continue;
            }
            let in_d = idx.deg(start, false);
            let out_d = idx.deg(start, true);
            if in_d == 1 && out_d == 1 {
                continue;
            }
            if in_d == 0 && out_d == 0 && idx.counts[start] <= 1 {
                continue;
            }

            let uid = nodes.len() as u32;
            let mut kmer_seq: Vec<(u32, bool)> = Vec::new();
            kmer_seq.push((start as u32, true));
            node_of[start] = uid;
            node_fwd[start] = true;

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

            let mut prefix: Vec<(u32, bool)> = Vec::new();
            if in_d == 1 {
                let mut ck = start as u32;
                let mut cf = false;
                loop {
                    let b = idx.first_base(ck as usize, cf);
                    let (nkey, nf, _) = step_fwd(idx.keys[ck as usize], cf, b, k, mask);
                    let Some(ni) = idx.find(nkey) else { break };
                    if node_of[ni as usize] != EMPTY { break; }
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

            // Canonicalize linear unitig orientation independently of shard vs global key ordering
            // so CPU sharded and GPU/-noHash globally-sorted indexes emit identical contig strands.
            let orient_kmer = |(ki, kf): (u32, bool)| -> u64 {
                if kf {
                    idx.keys[ki as usize]
                } else {
                    revcomp_u64(idx.keys[ki as usize], k)
                }
            };
            let first_kmer_cand = orient_kmer(full[0]);
            let rc_last_kmer = revcomp_u64(orient_kmer(*full.last().unwrap()), k);
            if rc_last_kmer < first_kmer_cand {
                full.reverse();
                for (ki, kf) in &mut full {
                    *kf = !*kf;
                    node_fwd[*ki as usize] = *kf;
                }
            }

            let (first_i, first_f) = full[0];
            let first_kmer = orient_kmer((first_i, first_f));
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

        // Pass 2: remaining walks (isolated cycles, plus any open walks left over when
        // in_d == 1 && out_d == 1 k-mers terminate at an already-assigned node).
        for start in 0..n {
            if node_of[start] != EMPTY {
                continue;
            }
            let uid = nodes.len() as u32;
            let mut full: Vec<(u32, bool)> = Vec::new();
            let mut ck = start as u32;
            let mut cf = true;
            let mut is_closed_cycle = false;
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
                if ni == start as u32 && nf {
                    is_closed_cycle = true;
                    break;
                }
                ck = ni;
                cf = nf;
            }
            if full.is_empty() {
                continue;
            }
            // Only rotate when the walk actually closed back to (start, true); open walks
            // must NEVER be rotated across their endpoints (would introduce unsupported bases).
            let orient_cyc = |(ki, kf): (u32, bool)| -> u64 {
                if kf {
                    idx.keys[ki as usize]
                } else {
                    revcomp_u64(idx.keys[ki as usize], k)
                }
            };
            if is_closed_cycle {
                let clen = full.len();
                let mut best_km = u64::MAX;
                let mut best_idx = 0usize;
                let mut best_rev = false;
                for (ci, &item) in full.iter().enumerate() {
                    let km = orient_cyc(item);
                    if km < best_km {
                        best_km = km;
                        best_idx = ci;
                        best_rev = false;
                    }
                    let rckm = revcomp_u64(km, k);
                    if rckm < best_km {
                        best_km = rckm;
                        best_idx = ci;
                        best_rev = true;
                    }
                }
                if best_rev {
                    full.reverse();
                    for (ki, kf) in &mut full {
                        *kf = !*kf;
                        node_fwd[*ki as usize] = *kf;
                    }
                    full.rotate_left(clen - 1 - best_idx);
                } else if best_idx != 0 {
                    full.rotate_left(best_idx);
                }
            } else {
                // Open walk: extend backwards as well if in_d == 1, then canonicalize linear strand.
                let mut prefix: Vec<(u32, bool)> = Vec::new();
                if idx.deg(start, false) == 1 {
                    let mut pck = start as u32;
                    let mut pcf = false;
                    loop {
                        let b = idx.first_base(pck as usize, pcf);
                        let (nkey, nf, _) = step_fwd(idx.keys[pck as usize], pcf, b, k, mask);
                        let Some(ni) = idx.find(nkey) else { break };
                        if node_of[ni as usize] != EMPTY { break; }
                        if idx.deg(ni as usize, !nf) != 1 { break; }
                        node_of[ni as usize] = uid;
                        node_fwd[ni as usize] = !nf;
                        prefix.push((ni, !nf));
                        pck = ni;
                        pcf = nf;
                        if idx.deg(pck as usize, pcf) != 1 { break; }
                    }
                }
                if !prefix.is_empty() {
                    prefix.reverse();
                    prefix.extend_from_slice(&full);
                    full = prefix;
                }
                let first_kmer_cand = orient_cyc(full[0]);
                let rc_last_kmer = revcomp_u64(orient_cyc(*full.last().unwrap()), k);
                if rc_last_kmer < first_kmer_cand {
                    full.reverse();
                    for (ki, kf) in &mut full {
                        *kf = !*kf;
                        node_fwd[*ki as usize] = *kf;
                    }
                }
            }
            let (first_i, first_f) = full[0];
            let first_kmer = orient_cyc((first_i, first_f));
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
                    let to_fwd = node_fwd[ni as usize] == nf;
                    let edge = UEdge { to, to_fwd };
                    let list = nodes[uid].out_edges_mut(at_fwd);
                    if !list.contains(&edge) {
                        list.push(edge);
                    }
                }
            }
        }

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

    #[inline]
    fn add_edge_sym(&mut self, a: u32, a_fwd: bool, b: u32, b_fwd: bool) {
        let e_ab = UEdge { to: b, to_fwd: b_fwd };
        let l1 = self.nodes[a as usize].out_edges_mut(a_fwd);
        if !l1.contains(&e_ab) {
            l1.push(e_ab);
            l1.sort_by_key(|e| (e.to, e.to_fwd));
        }
        let e_ba = UEdge { to: a, to_fwd: !a_fwd };
        let l2 = self.nodes[b as usize].out_edges_mut(!b_fwd);
        if !l2.contains(&e_ba) {
            l2.push(e_ba);
            l2.sort_by_key(|e| (e.to, e.to_fwd));
        }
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
                    let v_in = self.nodes[v].out_edges(!v_fwd);
                    if v_in.len() != 1 || v_in[0].to != u as u32 || v_in[0].to_fwd != !u_fwd {
                        break;
                    }

                    let v_out = std::mem::take(&mut self.nodes[v].fwd_out);
                    let v_rev = std::mem::take(&mut self.nodes[v].rev_out);
                    let v_new_out = if v_fwd { v_out } else { v_rev };
                    let v_seq = std::mem::take(&mut self.nodes[v].seq);
                    let v_cov = self.nodes[v].cov_sum;
                    let v_km = self.nodes[v].kmer_count;
                    self.nodes[v].alive = false;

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
                        let mut pre: Vec<u8> = tail.iter().rev().map(|&b| comp_base(b)).collect();
                        pre.extend_from_slice(&self.nodes[u].seq);
                        self.nodes[u].seq = pre;
                    }
                    self.nodes[u].cov_sum += v_cov;
                    self.nodes[u].kmer_count += v_km;

                    self.nodes[u].out_edges_mut(u_fwd).clear();
                    for e2 in &v_new_out {
                        let back_old = UEdge { to: v as u32, to_fwd: !v_fwd };
                        let back_new = UEdge { to: u as u32, to_fwd: !u_fwd };
                        let mut target = *e2;
                        if target.to == v as u32 {
                            target = UEdge {
                                to: u as u32,
                                to_fwd: if target.to_fwd == v_fwd { u_fwd } else { !u_fwd },
                            };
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

    /// Clips dead-end tips in Velvet k-mer length coordinates (`kmer_count <= 2*k`),
    /// plus low-coverage single-read error tips up to `max_read_kmers`.
    fn clip_tips(&mut self, max_tip_kmers: u64, max_read_kmers: u64) -> usize {
        let mut clipped = 0usize;
        let mut to_del: Vec<u32> = Vec::new();
        for u in 0..self.nodes.len() {
            let nd = &self.nodes[u];
            if !nd.alive {
                continue;
            }
            let km = nd.kmer_count;
            let my_cov = nd.mean_cov();
            let short_tip = km <= max_tip_kmers;
            let long_err_tip = km <= max_read_kmers && my_cov <= 2.5;
            if !short_tip && !long_err_tip {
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
            let has_better = siblings.iter().any(|s| {
                if s.to == u as u32 {
                    return false;
                }
                let sn = &self.nodes[s.to as usize];
                if !sn.alive {
                    return false;
                }
                if short_tip {
                    sn.kmer_count > km || sn.mean_cov() > my_cov * 1.1
                } else {
                    sn.mean_cov() >= (my_cov * 2.0).max(5.0) || sn.kmer_count > km * 2
                }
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

    /// Tour Bus bubble popping with banded Levenshtein alignment (supports 1..max_gap_count indels).
    fn merge_bubbles(&mut self, max_branch_len: usize, max_divergence: f64, max_gap_count: usize) -> usize {
        let mut merged = 0usize;
        let max_km = max_branch_len as u64;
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
                    if self.nodes[a_e.to as usize].kmer_count > max_km { continue; }
                    let a_next = self.nodes[a_e.to as usize].out_edges(a_e.to_fwd);
                    if a_next.len() != 1 { continue; }
                    let a_in = self.nodes[a_e.to as usize].out_edges(!a_e.to_fwd);
                    if a_in.len() != 1 { continue; }
                    let target = a_next[0];

                    for j in (i + 1)..outs.len() {
                        let b_e = outs[j];
                        if b_e.to == a_e.to || !self.nodes[b_e.to as usize].alive { continue; }
                        if self.nodes[b_e.to as usize].kmer_count > max_km { continue; }
                        let b_next = self.nodes[b_e.to as usize].out_edges(b_e.to_fwd);
                        if b_next.len() != 1 || b_next[0] != target { continue; }
                        let b_in = self.nodes[b_e.to as usize].out_edges(!b_e.to_fwd);
                        if b_in.len() != 1 { continue; }

                        let sa = &self.nodes[a_e.to as usize].seq;
                        let sb = &self.nodes[b_e.to as usize].seq;
                        let max_l = sa.len().max(sb.len()).max(1);
                        let max_edits = ((max_l as f64) * max_divergence).floor() as usize;
                        if banded_edit_distance(sa, a_e.to_fwd, sb, b_e.to_fwd, max_edits, max_gap_count).is_none() {
                            continue;
                        }

                        let ca = self.nodes[a_e.to as usize].cov_sum;
                        let cb = self.nodes[b_e.to as usize].cov_sum;
                        let (win, lose) = if ca > cb || (ca == cb && sa <= sb) {
                            (a_e.to, b_e.to)
                        } else {
                            (b_e.to, a_e.to)
                        };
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

    /// Resolves short repeats (`kmer_count + k + 1 <= max_read_len`) spanned directly by single reads.
    fn resolve_short_repeats_reads(&mut self, reads: &ReadSet, max_read_len: usize, threads: usize) -> usize {
        let ku = self.k as usize;
        if reads.is_empty() || max_read_len < ku + 2 {
            return 0;
        }
        let max_rep_kmers = (max_read_len - ku - 1) as u64;

        struct RepeatCand {
            node_id: u32,
            delta: usize, // kmer_count + 1
            in_edges: Vec<UEdge>,
            out_edges: Vec<UEdge>,
            out_kmers: Vec<u64>,
        }

        let mut cands: Vec<RepeatCand> = Vec::new();
        // Map canonical incoming boundary k-mer -> list of (cand_idx, in_idx, expected_is_fwd)
        let mut in_map: FxHashMap<u64, Vec<(u32, u8, bool)>> = FxHashMap::default();

        for (uid, nd) in self.nodes.iter().enumerate() {
            if !nd.alive || nd.kmer_count > max_rep_kmers {
                continue;
            }
            let m = nd.rev_out.len();
            let n = nd.fwd_out.len();
            if !(2..=4).contains(&m) || !(2..=4).contains(&n) || m != n {
                continue;
            }
            // Reject self-loops or neighbors shorter than k.
            let mut ok = true;
            for e in nd.rev_out.iter().chain(nd.fwd_out.iter()) {
                if e.to == uid as u32 || !self.nodes[e.to as usize].alive || self.nodes[e.to as usize].seq.len() < ku {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }

            let ci = cands.len() as u32;
            let mut out_kmers = Vec::with_capacity(n);
            for oe in &nd.fwd_out {
                let v = &self.nodes[oe.to as usize];
                out_kmers.push(pack_oriented_kmer(&v.seq, self.k, oe.to_fwd));
            }
            for (in_idx, ie) in nd.rev_out.iter().enumerate() {
                let u = &self.nodes[ie.to as usize];
                let km = pack_end_kmer_leaving(&u.seq, self.k, !ie.to_fwd);
                let rc = revcomp_u64(km, self.k);
                let (can, is_fwd) = canonicalize(km, rc);
                in_map.entry(can).or_default().push((ci, in_idx as u8, is_fwd));
            }
            cands.push(RepeatCand {
                node_id: uid as u32,
                delta: nd.kmer_count as usize + 1,
                in_edges: nd.rev_out.clone(),
                out_edges: nd.fwd_out.clone(),
                out_kmers,
            });
        }

        if cands.is_empty() {
            return 0;
        }

        let mut in_bloom = KmerBloom::new(in_map.len() * 8, 4096);
        for &k_in in in_map.keys() {
            in_bloom.insert(k_in);
        }

        let k = self.k;
        let mask = kmer_mask(k);
        let shift = 2 * (k - 1);
        let n_reads = reads.len();
        let n_threads = threads.clamp(1, 64).min(n_reads.max(1));
        let n_cands = cands.len();

        let scan_range = |start: usize, end: usize| -> Vec<[u32; 16]> {
            let mut votes = vec![[0u32; 16]; n_cands];
            for ridx in start..end {
                let seq = reads.read_codes(ridx);
                let rlen = seq.len();
                if rlen < ku + 2 {
                    continue;
                }
                let mut fwd = 0u64;
                let mut rc = 0u64;
                let mut valid = 0usize;
                for (pos, &b) in seq.iter().enumerate() {
                    if b > 3 {
                        valid = 0;
                        fwd = 0;
                        rc = 0;
                        continue;
                    }
                    fwd = ((fwd << 2) | b as u64) & mask;
                    rc = (rc >> 2) | ((3u64 - b as u64) << shift);
                    valid += 1;
                    if valid < ku {
                        continue;
                    }
                    let (can, r_fwd) = canonicalize(fwd, rc);
                    if !in_bloom.may_contain(can) {
                        continue;
                    }
                    let Some(hits) = in_map.get(&can) else {
                        continue;
                    };
                    let start_pos = pos + 1 - ku;
                    for &(ci, in_idx, exp_fwd) in hits {
                        let cand = &cands[ci as usize];
                        let delta = cand.delta;
                        if r_fwd == exp_fwd {
                            let out_start = start_pos + delta;
                            if out_start + ku > rlen {
                                continue;
                            }
                            let mut ok_b = true;
                            let mut okm = 0u64;
                            for &ob in &seq[out_start..out_start + ku] {
                                if ob > 3 {
                                    ok_b = false;
                                    break;
                                }
                                okm = (okm << 2) | ob as u64;
                            }
                            if ok_b {
                                for (oj, &target) in cand.out_kmers.iter().enumerate() {
                                    if okm == target {
                                        votes[ci as usize][(in_idx as usize) * 4 + oj] += 1;
                                        break;
                                    }
                                }
                            }
                        } else if start_pos >= delta {
                            let out_start = start_pos - delta;
                            let mut ok_b = true;
                            let mut okm = 0u64;
                            for &ob in seq[out_start..out_start + ku].iter().rev() {
                                if ob > 3 {
                                    ok_b = false;
                                    break;
                                }
                                okm = (okm << 2) | comp_base(ob) as u64;
                            }
                            if ok_b {
                                for (oj, &target) in cand.out_kmers.iter().enumerate() {
                                    if okm == target {
                                        votes[ci as usize][(in_idx as usize) * 4 + oj] += 1;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            votes
        };

        let mut total_votes = vec![[0u32; 16]; n_cands];
        if n_threads <= 1 || n_reads < 2048 {
            total_votes = scan_range(0, n_reads);
        } else {
            let chunk = (n_reads + n_threads - 1) / n_threads;
            let parts: Vec<Vec<[u32; 16]>> = thread::scope(|sc| {
                let mut hs = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let s = t * chunk;
                    if s >= n_reads { break; }
                    let e = (s + chunk).min(n_reads);
                    hs.push(sc.spawn(move || scan_range(s, e)));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for p in parts {
                for (ci, arr) in p.into_iter().enumerate() {
                    for slot in 0..16 {
                        total_votes[ci][slot] += arr[slot];
                    }
                }
            }
        }

        let mut resolved = 0usize;
        for (ci, cand) in cands.into_iter().enumerate() {
            let m = cand.in_edges.len();
            if !self.nodes[cand.node_id as usize].alive {
                continue;
            }
            let v = &total_votes[ci];
            if let Some(perm) = find_clean_bijection(v, m, 2) {
                self.unwind_repeat_node(cand.node_id, &cand.in_edges, &cand.out_edges, &perm);
                resolved += 1;
            }
        }
        resolved
    }

    fn unwind_repeat_node(&mut self, r_id: u32, in_edges: &[UEdge], out_edges: &[UEdge], perm: &[usize]) {
        let m = in_edges.len();
        let orig_seq = self.nodes[r_id as usize].seq.clone();
        let orig_cov = self.nodes[r_id as usize].cov_sum;
        let orig_km = self.nodes[r_id as usize].kmer_count;
        // Guard against stale snapshots when an earlier repeat unwind in the same pass deleted
        // or rewired an adjacent repeat neighbor (Carbon P1).
        if !self.nodes[r_id as usize].alive
            || self.nodes[r_id as usize].rev_out != in_edges
            || self.nodes[r_id as usize].fwd_out != out_edges
            || in_edges.iter().any(|e| !self.nodes[e.to as usize].alive)
            || out_edges.iter().any(|e| !self.nodes[e.to as usize].alive)
        {
            return;
        }
        self.delete_node(r_id);

        let split_cov = orig_cov / (m as u64).max(1);
        for (i, &j) in perm.iter().enumerate() {
            let ie = in_edges[i];
            let oe = out_edges[j];
            if !self.nodes[ie.to as usize].alive || !self.nodes[oe.to as usize].alive {
                continue;
            }
            let new_id = self.nodes.len() as u32;
            self.nodes.push(UNode {
                seq: orig_seq.clone(),
                cov_sum: split_cov,
                kmer_count: orig_km,
                alive: true,
                fwd_out: Vec::new(),
                rev_out: Vec::new(),
            });
            // Connect incoming neighbor (leaving at `!ie.to_fwd`) -> `new_id` (entering at 5' = true).
            self.add_edge_sym(ie.to, !ie.to_fwd, new_id, true);
            // Connect `new_id` (leaving at 3' = true) -> outgoing neighbor (entering at `oe.to_fwd`).
            self.add_edge_sym(new_id, true, oe.to, oe.to_fwd);
        }
    }

    /// Resolves remaining short repeats (`kmer_count < ins_length`) using concordant paired-end reads (Pebble).
    fn resolve_repeats_paired(
        &mut self,
        reads: &ReadSet,
        ins_length: i64,
        ins_sd: i64,
        min_pair_support: usize,
        threads: usize,
    ) -> usize {
        let ku = self.k as usize;
        if reads.len() < 2 || ins_length <= ku as i64 {
            return 0;
        }
        let max_rep_kmers = (ins_length as u64).saturating_sub(1);

        struct PeCand {
            node_id: u32,
            rep_kmers: i64,
            in_edges: Vec<UEdge>,
            out_edges: Vec<UEdge>,
        }

        let mut cands: Vec<PeCand> = Vec::new();
        let mut neigh_nodes: FxHashSet<usize> = FxHashSet::default();
        // Map (neighbor_node, facing_repeat_is_3p) -> list of (cand_idx, is_out_side, slot_idx)
        let mut side_map: FxHashMap<(usize, bool), Vec<(usize, bool, usize)>> = FxHashMap::default();

        for (uid, nd) in self.nodes.iter().enumerate() {
            if !nd.alive || nd.kmer_count > max_rep_kmers {
                continue;
            }
            let m = nd.rev_out.len();
            let n = nd.fwd_out.len();
            if !(2..=4).contains(&m) || !(2..=4).contains(&n) || m != n {
                continue;
            }
            let mut ok = true;
            for e in nd.rev_out.iter().chain(nd.fwd_out.iter()) {
                if e.to == uid as u32 || !self.nodes[e.to as usize].alive || self.nodes[e.to as usize].seq.len() < ku {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let ci = cands.len();
            for (i, ie) in nd.rev_out.iter().enumerate() {
                neigh_nodes.insert(ie.to as usize);
                // Leaving `ie.to` towards `R` exits at `!ie.to_fwd`.
                side_map.entry((ie.to as usize, !ie.to_fwd)).or_default().push((ci, false, i));
            }
            for (j, oe) in nd.fwd_out.iter().enumerate() {
                neigh_nodes.insert(oe.to as usize);
                // Leaving `oe.to` towards `R` exits at `!oe.to_fwd`.
                side_map.entry((oe.to as usize, !oe.to_fwd)).or_default().push((ci, true, j));
            }
            cands.push(PeCand {
                node_id: uid as u32,
                rep_kmers: nd.kmer_count as i64,
                in_edges: nd.rev_out.clone(),
                out_edges: nd.fwd_out.clone(),
            });
        }

        if cands.is_empty() {
            return 0;
        }

        let k = self.k;
        let mask = kmer_mask(k);
        let shift = 2 * (k - 1);
        let window = (ins_length + 3 * ins_sd.max(20)) as usize;

        // Index unique anchor k-mers near ends of participating neighbor nodes.
        let mut anchor: FxHashMap<u64, Option<(usize, usize, bool)>> = FxHashMap::default();
        let mut neigh_sorted: Vec<usize> = neigh_nodes.into_iter().collect();
        neigh_sorted.sort_unstable();
        for nidx in neigh_sorted {
            let seq = &self.nodes[nidx].seq;
            let ranges = if seq.len() <= window * 2 {
                vec![(0usize, seq.len())]
            } else {
                vec![(0usize, window), (seq.len() - window, seq.len())]
            };
            for (rs, re) in ranges {
                if re - rs < ku { continue; }
                let mut fwd = 0u64;
                let mut rc = 0u64;
                let mut valid = 0usize;
                for pos in rs..re {
                    let b = seq[pos];
                    if b > 3 { valid = 0; fwd = 0; rc = 0; continue; }
                    fwd = ((fwd << 2) | b as u64) & mask;
                    rc = (rc >> 2) | ((3u64 - b as u64) << shift);
                    valid += 1;
                    if valid >= ku {
                        let (key, is_fwd) = canonicalize(fwd, rc);
                        let start_pos = pos + 1 - ku;
                        anchor
                            .entry(key)
                            .and_modify(|v| { if v.is_some() { *v = None; } })
                            .or_insert(Some((nidx, start_pos, is_fwd)));
                    }
                }
            }
        }

        let mut anchor_bloom = KmerBloom::new(anchor.len() * 4, 32768);
        for (&ak, av) in &anchor {
            if av.is_some() {
                anchor_bloom.insert(ak);
            }
        }

        let n_slots = reads.len().saturating_sub(1);
        let n_threads = threads.clamp(1, 64).min(n_slots.max(1));
        let n_cands = cands.len();
        let tol = (ins_sd * 4).max(80);
        let lo_ins = (ins_length - tol).max(ku as i64);
        let hi_ins = ins_length + tol;
        let node_lens: Vec<i64> = self.nodes.iter().map(|n| n.seq.len() as i64).collect();

        let scan_pairs = |r_start: usize, r_end: usize| -> Vec<[u32; 16]> {
            let mut votes = vec![[0u32; 16]; n_cands];
            for i in r_start..r_end {
                if reads.is_mate2[i] || !reads.is_mate2[i + 1] {
                    continue;
                }
                let r1 = reads.read_codes(i);
                let Some((c1, d1_end, f1)) = map_read_dist_to_end(r1, k, mask, shift, &anchor, &anchor_bloom, &node_lens) else {
                    continue;
                };
                let r2 = reads.read_codes(i + 1);
                let Some((c2, d2_end, f2)) = map_read_dist_to_end(r2, k, mask, shift, &anchor, &anchor_bloom, &node_lens) else {
                    continue;
                };
                if c1 == c2 {
                    continue;
                }
                let Some(s1) = side_map.get(&(c1, f1)) else { continue };
                let Some(s2) = side_map.get(&(c2, f2)) else { continue };
                for &(ci1, is_out1, idx1) in s1 {
                    for &(ci2, is_out2, idx2) in s2 {
                        if ci1 != ci2 || is_out1 == is_out2 {
                            continue;
                        }
                        let est = d1_end + d2_end + cands[ci1].rep_kmers - (ku as i64 - 1);
                        if est >= lo_ins && est <= hi_ins {
                            let (ii, oj) = if !is_out1 { (idx1, idx2) } else { (idx2, idx1) };
                            votes[ci1][ii * 4 + oj] += 1;
                        }
                    }
                }
            }
            votes
        };

        let mut total_votes = vec![[0u32; 16]; n_cands];
        if n_threads <= 1 || n_slots < 4096 {
            total_votes = scan_pairs(0, n_slots);
        } else {
            let chunk = (n_slots + n_threads - 1) / n_threads;
            let parts: Vec<Vec<[u32; 16]>> = thread::scope(|sc| {
                let mut hs = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let s = t * chunk;
                    if s >= n_slots { break; }
                    let e = (s + chunk).min(n_slots);
                    hs.push(sc.spawn(move || scan_pairs(s, e)));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for p in parts {
                for (ci, arr) in p.into_iter().enumerate() {
                    for slot in 0..16 {
                        total_votes[ci][slot] += arr[slot];
                    }
                }
            }
        }

        let min_sup = (min_pair_support as u32).clamp(2, 3);
        let mut resolved = 0usize;
        for (ci, cand) in cands.into_iter().enumerate() {
            let m = cand.in_edges.len();
            if !self.nodes[cand.node_id as usize].alive {
                continue;
            }
            if let Some(perm) = find_clean_bijection(&total_votes[ci], m, min_sup) {
                self.unwind_repeat_node(cand.node_id, &cand.in_edges, &cand.out_edges, &perm);
                resolved += 1;
            }
        }
        resolved
    }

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

/// Finds a unique 1-to-1 matching in an `m x m` vote matrix where every matched entry has
/// `>= min_votes` and `>= 4x` the runner-up in both its row and its column.
fn find_clean_bijection(votes: &[u32; 16], m: usize, min_votes: u32) -> Option<Vec<usize>> {
    let mut perm = vec![0usize; m];
    let mut used_col = [false; 4];
    for i in 0..m {
        let mut best_j = 0usize;
        let mut best_v = 0u32;
        let mut second_v = 0u32;
        for j in 0..m {
            let v = votes[i * 4 + j];
            if v > best_v {
                second_v = best_v;
                best_v = v;
                best_j = j;
            } else if v > second_v {
                second_v = v;
            }
        }
        if best_v < min_votes || best_v < second_v.saturating_mul(4) || used_col[best_j] {
            return None;
        }
        // Also check column dominance for `best_j`.
        let mut col_second = 0u32;
        for i2 in 0..m {
            if i2 != i {
                col_second = col_second.max(votes[i2 * 4 + best_j]);
            }
        }
        if best_v < col_second.saturating_mul(4) {
            return None;
        }
        used_col[best_j] = true;
        perm[i] = best_j;
    }
    Some(perm)
}

/// Maps a read to a unique anchor k-mer on a contig/node, returning `(contig_idx, dist_from_5p_to_facing_end, read_is_fwd)`.
/// Exact coordinate math:
/// - `read_fwd == true`: read 5' starts at `cpos - o`, facing 3' end (`L`), so `dist = L - (cpos - o)`.
/// - `read_fwd == false`: read 5' starts at `cpos + k + o`, facing 5' end (`0`), so `dist = cpos + k + o`.
#[inline]
fn map_read_dist_to_end(
    seq: &[u8],
    k: u32,
    mask: u64,
    shift: u32,
    anchor: &FxHashMap<u64, Option<(usize, usize, bool)>>,
    bloom: &KmerBloom,
    node_lens: &[i64],
) -> Option<(usize, i64, bool)> {
    let ku = k as usize;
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
            if !bloom.may_contain(key) {
                continue;
            }
            if let Some(Some((cidx, cpos, c_fwd))) = anchor.get(&key) {
                let o = (i + 1 - ku) as i64;
                let read_fwd = r_fwd == *c_fwd;
                let d = if read_fwd {
                    node_lens[*cidx] - (*cpos as i64 - o)
                } else {
                    *cpos as i64 + ku as i64 + o
                };
                return Some((*cidx, d, read_fwd));
            }
        }
    }
    None
}

/// Maps a read returning `(contig_idx, coord_5p, read_is_fwd)` for exact same-contig insert estimation.
#[inline]
fn map_read_5p_coord(
    seq: &[u8],
    k: u32,
    mask: u64,
    shift: u32,
    anchor: &FxHashMap<u64, Option<(usize, usize, bool)>>,
    bloom: &KmerBloom,
) -> Option<(usize, i64, bool)> {
    let ku = k as usize;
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
            if !bloom.may_contain(key) {
                continue;
            }
            if let Some(Some((cidx, cpos, c_fwd))) = anchor.get(&key) {
                let o = (i + 1 - ku) as i64;
                let read_fwd = r_fwd == *c_fwd;
                let coord_5p = if read_fwd {
                    *cpos as i64 - o
                } else {
                    *cpos as i64 + ku as i64 + o
                };
                return Some((*cidx, coord_5p, read_fwd));
            }
        }
    }
    None
}

/// Automatically estimates paired-end insert length (median) and SD (1.4826 * MAD) from long unitigs.
fn estimate_insert_length(
    nodes: &[UNode],
    reads: &ReadSet,
    k: u32,
    threads: usize,
) -> Option<(i64, i64)> {
    let ku = k as usize;
    if reads.len() < 2 || k > 31 {
        return None;
    }
    let mask = kmer_mask(k);
    let shift = 2 * (k - 1);

    // Index unique k-mers from long alive unitigs (>= 500 bp; fallback >= 200 bp).
    let min_long = if nodes.iter().filter(|n| n.alive && n.seq.len() >= 1000).count() >= 5 {
        1000usize
    } else {
        200usize
    };
    let mut anchor: FxHashMap<u64, Option<(usize, usize, bool)>> = FxHashMap::default();
    for (nid, nd) in nodes.iter().enumerate() {
        if !nd.alive || nd.seq.len() < min_long.max(ku) {
            continue;
        }
        // Sample every 4th k-mer on long contigs for speed + low memory while keeping high hit rate.
        let mut fwd = 0u64;
        let mut rc = 0u64;
        let mut valid = 0usize;
        for (pos, &b) in nd.seq.iter().enumerate() {
            if b > 3 { valid = 0; fwd = 0; rc = 0; continue; }
            fwd = ((fwd << 2) | b as u64) & mask;
            rc = (rc >> 2) | ((3u64 - b as u64) << shift);
            valid += 1;
            if valid >= ku && ((pos & 3) == 0) {
                let (key, is_fwd) = canonicalize(fwd, rc);
                let start_pos = pos + 1 - ku;
                anchor
                    .entry(key)
                    .and_modify(|v| { if v.is_some() { *v = None; } })
                    .or_insert(Some((nid, start_pos, is_fwd)));
            }
        }
    }
    if anchor.is_empty() {
        return None;
    }
    let mut anchor_bloom = KmerBloom::new(anchor.len() * 4, 65536);
    for (&ak, av) in &anchor {
        if av.is_some() {
            anchor_bloom.insert(ak);
        }
    }

    let n_slots = reads.len().saturating_sub(1);
    let n_threads = threads.clamp(1, 64).min(n_slots.max(1));
    let scan_ins = |r_start: usize, r_end: usize| -> Vec<i64> {
        let mut ins_list = Vec::new();
        for i in r_start..r_end {
            if reads.is_mate2[i] || !reads.is_mate2[i + 1] {
                continue;
            }
            let r1 = reads.read_codes(i);
            let Some((c1, p1, f1)) = map_read_5p_coord(r1, k, mask, shift, &anchor, &anchor_bloom) else {
                continue;
            };
            let r2 = reads.read_codes(i + 1);
            let Some((c2, p2, f2)) = map_read_5p_coord(r2, k, mask, shift, &anchor, &anchor_bloom) else {
                continue;
            };
            if c1 == c2 && f1 != f2 {
                let ins = if f1 { p2 - p1 } else { p1 - p2 };
                if ins >= ku as i64 + 10 && ins <= 10_000 {
                    ins_list.push(ins);
                }
            }
        }
        ins_list
    };

    let mut inserts: Vec<i64> = if n_threads <= 1 || n_slots < 4096 {
        scan_ins(0, n_slots)
    } else {
        let chunk = (n_slots + n_threads - 1) / n_threads;
        let parts: Vec<Vec<i64>> = thread::scope(|sc| {
            let mut hs = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let s = t * chunk;
                if s >= n_slots { break; }
                let e = (s + chunk).min(n_slots);
                hs.push(sc.spawn(move || scan_ins(s, e)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut all = Vec::new();
        for mut p in parts {
            all.append(&mut p);
        }
        all
    };

    if inserts.len() < 20 {
        return None;
    }
    inserts.sort_unstable();
    let median = inserts[inserts.len() / 2];
    let mut abs_devs: Vec<i64> = inserts.iter().map(|&x| (x - median).abs()).collect();
    abs_devs.sort_unstable();
    let mad = abs_devs[abs_devs.len() / 2];
    let sd = (((mad as f64) * 1.4826).round() as i64).clamp(10, (median / 3).max(20));
    Some((median, sd))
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

/// Searches for an exact suffix/prefix overlap near `expected_ov` when merging adjacent contigs.
fn find_exact_overlap(a: &[u8], b: &[u8], expected_ov: usize, max_ov: usize) -> Option<usize> {
    let cap = max_ov.min(a.len()).min(b.len());
    if cap < 5 {
        return None;
    }
    let lo = expected_ov.saturating_sub(8).max(5);
    let hi = (expected_ov + 8).min(cap);
    for ov in (lo..=hi).rev() {
        if a[a.len() - ov..] == b[..ov] {
            return Some(ov);
        }
    }
    None
}

/// Fast deterministic parallel paired-end scaffolding on the final long contigs.
fn scaffold_paired_end_fast(
    contigs: Vec<Unitig>,
    reads: &ReadSet,
    k: u32,
    ins_length: i64,
    ins_sd: i64,
    min_pair_count: usize,
    min_contig_lgth: usize,
    exp_cov_opt: Option<f64>,
    threads: usize,
) -> (Vec<Unitig>, usize) {
    if contigs.len() < 2 || reads.len() < 2 || k > 31 {
        return (contigs, 0);
    }
    let ku = k as usize;
    let mask = kmer_mask(k);
    let shift = 2 * (k - 1);
    let window = (ins_length.max(200) + 3 * ins_sd.max(50)) as usize;
    let repeat_cov_cap = exp_cov_opt.map(|e| (e * 1.55).max(e + 4.0));

    let mut anchor: FxHashMap<u64, Option<(usize, usize, bool)>> = FxHashMap::default();
    for (cidx, c) in contigs.iter().enumerate() {
        if c.seq.len() < min_contig_lgth.max(ku) {
            continue;
        }
        // Skip high-copy collapsed repeats so mates overhanging a repeat anchor cleanly into unique flanks.
        if let Some(cap) = repeat_cov_cap {
            if c.mean_cov() > cap {
                continue;
            }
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

    let mut anchor_bloom = KmerBloom::new(anchor.len() * 4, 32768);
    for (&ak, av) in &anchor {
        if av.is_some() {
            anchor_bloom.insert(ak);
        }
    }

    let max_dist = ins_length.max(200) + 4 * ins_sd.max(50);
    let c_lens: Vec<i64> = contigs.iter().map(|c| c.seq.len() as i64).collect();
    let n_slots = reads.len().saturating_sub(1);
    let n_threads = threads.clamp(1, 64).min(n_slots.max(1));

    let scan_links = |r_start: usize, r_end: usize| -> BTreeMap<((usize, bool), (usize, bool)), (usize, i64)> {
        let mut links: BTreeMap<((usize, bool), (usize, bool)), (usize, i64)> = BTreeMap::new();
        for i in r_start..r_end {
            if reads.is_mate2[i] || !reads.is_mate2[i + 1] {
                continue;
            }
            let r1 = reads.read_codes(i);
            let Some((c1, d1, f1)) = map_read_dist_to_end(r1, k, mask, shift, &anchor, &anchor_bloom, &c_lens) else {
                continue;
            };
            let r2 = reads.read_codes(i + 1);
            let Some((c2, d2, f2)) = map_read_dist_to_end(r2, k, mask, shift, &anchor, &anchor_bloom, &c_lens) else {
                continue;
            };
            if c1 != c2 && d1 >= 0 && d2 >= 0 && d1 + d2 <= max_dist {
                let gap = ins_length - (d1 + d2);
                let e1 = (c1, f1);
                let e2 = (c2, f2);
                let key = if e1 < e2 { (e1, e2) } else { (e2, e1) };
                let entry = links.entry(key).or_insert((0, 0));
                entry.0 += 1;
                entry.1 += gap;
            }
        }
        links
    };

    let mut links: BTreeMap<((usize, bool), (usize, bool)), (usize, i64)> = BTreeMap::new();
    if n_threads <= 1 || n_slots < 4096 {
        links = scan_links(0, n_slots);
    } else {
        let chunk = (n_slots + n_threads - 1) / n_threads;
        let parts: Vec<BTreeMap<((usize, bool), (usize, bool)), (usize, i64)>> = thread::scope(|sc| {
            let mut hs = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let s = t * chunk;
                if s >= n_slots { break; }
                let e = (s + chunk).min(n_slots);
                hs.push(sc.spawn(move || scan_links(s, e)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for part in parts {
            for (k_link, (cnt, gsum)) in part {
                let e = links.entry(k_link).or_insert((0, 0));
                e.0 += cnt;
                e.1 += gsum;
            }
        }
    }

    let mut strong: Vec<(usize, i64, (usize, bool), (usize, bool))> = links
        .into_iter()
        .filter(|(_, (cnt, _))| *cnt >= min_pair_count)
        .map(|((e1, e2), (cnt, gap_sum))| (cnt, gap_sum / cnt as i64, e1, e2))
        .collect();
    strong.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)).then_with(|| a.3.cmp(&b.3)));

    let n_c = contigs.len();
    let mut chain_of: Vec<usize> = (0..n_c).collect();
    // `(contig_idx, forward_in_chain, signed_gap_before)`
    let mut chains: Vec<Vec<(usize, bool, i64)>> = (0..n_c)
        .map(|id| vec![(id, true, 0i64)])
        .collect();
    let mut joins = 0usize;
    let mut orient_of: Vec<bool> = vec![true; n_c];
    let mut used_end = FxHashSet::default();

    for (_cnt, gap, (c1, f1), (c2, f2)) in strong {
        let ch1 = chain_of[c1];
        let ch2 = chain_of[c2];
        if ch1 == ch2 { continue; }
        if used_end.contains(&(c1, f1)) || used_end.contains(&(c2, f2)) { continue; }

        let ch1_len = chains[ch1].len();
        let is_c1_head = chains[ch1][0].0 == c1;
        let is_c1_tail = chains[ch1][ch1_len - 1].0 == c1;
        let ch2_len = chains[ch2].len();
        let is_c2_head = chains[ch2][0].0 == c2;
        let is_c2_tail = chains[ch2][ch2_len - 1].0 == c2;
        if !(is_c1_head || is_c1_tail) || !(is_c2_head || is_c2_tail) {
            continue;
        }

        let c1_in_chain_end_right = orient_of[c1] == f1;
        if !c1_in_chain_end_right {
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

        if chains[ch1].last().map(|x| x.0) != Some(c1) || chains[ch2].first().map(|x| x.0) != Some(c2) {
            continue;
        }

        let mut tail = std::mem::take(&mut chains[ch2]);
        tail[0].2 = gap;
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
            let piece: Vec<u8> = if fwd {
                contigs[cid].seq.clone()
            } else {
                contigs[cid].seq.iter().rev().map(|&b| comp_base(b)).collect()
            };
            if idx == 0 {
                seq.extend_from_slice(&piece);
            } else if gap_before < 0 {
                let exp_ov = (-gap_before) as usize;
                if let Some(ov) = find_exact_overlap(&seq, &piece, exp_ov, ku * 2) {
                    seq.extend_from_slice(&piece[ov..]);
                } else {
                    seq.resize(seq.len() + 10, 4);
                    seq.extend_from_slice(&piece);
                }
            } else {
                let n_gap = gap_before.clamp(10, 5000) as usize;
                seq.resize(seq.len() + n_gap, 4);
                seq.extend_from_slice(&piece);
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

/// Top-level fast assembly pipeline operating on an owned `FlatKmerIndex` (zero duplicate copies).
pub fn run_assembly_fast_soa(
    mut fidx: FlatKmerIndex,
    reads: &ReadSet,
    opts: &VelvetgOpts,
    threads: usize,
) -> Result<AssemblyResult, String> {
    let k = fidx.k;
    if fidx.estimate_kmer_median() >= 8 {
        fidx.prune_error_edges(2);
    }
    let mut ug = UnitigGraph::from_flat_index(&fidx);
    drop(fidx);

    let max_read_len = (0..reads.len())
        .map(|i| (reads.offsets[i + 1] - reads.offsets[i]) as usize)
        .max()
        .unwrap_or(0);
    let max_tip_kmers = (2 * k as u64).max(32);
    let max_read_kmers = (max_read_len.saturating_sub(k as usize) + 1).max(max_tip_kmers as usize) as u64;

    let mut tips_clipped = 0usize;
    let mut bubbles_merged = 0usize;

    // 1. Iterative unitig-level tip clipping + Tour Bus bubble popping + concatenation BEFORE coverage cutoff.
    for _ in 0..10 {
        let t = ug.clip_tips(max_tip_kmers, max_read_kmers);
        let b = ug.merge_bubbles(opts.max_branch_length, opts.max_divergence, opts.max_gap_count);
        let m = ug.concatenate();
        tips_clipped += t;
        bubbles_merged += b;
        if t == 0 && b == 0 && m == 0 {
            break;
        }
    }

    // 1b. Early read-guided short-repeat unwinding so short unique segments between repeats merge before cov_cutoff.
    for _ in 0..2 {
        let r = ug.resolve_short_repeats_reads(reads, max_read_len, threads);
        if r == 0 {
            break;
        }
        ug.concatenate();
        tips_clipped += ug.clip_tips(max_tip_kmers, max_read_kmers);
        bubbles_merged += ug.merge_bubbles(opts.max_branch_length, opts.max_divergence, opts.max_gap_count);
        ug.concatenate();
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

    // 2. Apply coverage cutoff and max_coverage filters, then heal newly exposed tips/bubbles/chains.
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
        for _ in 0..6 {
            let t = ug.clip_tips(max_tip_kmers, max_read_kmers);
            let b = ug.merge_bubbles(opts.max_branch_length, opts.max_divergence, opts.max_gap_count);
            let m = ug.concatenate();
            tips_clipped += t;
            bubbles_merged += b;
            if t == 0 && b == 0 && m == 0 {
                break;
            }
        }
    }

    // 3. Read-guided short-repeat unwinding (resolves repeats shorter than read_len cleanly without N's).
    for _ in 0..3 {
        let r = ug.resolve_short_repeats_reads(reads, max_read_len, threads);
        if r == 0 {
            break;
        }
        ug.concatenate();
        tips_clipped += ug.clip_tips(max_tip_kmers, max_read_kmers);
        bubbles_merged += ug.merge_bubbles(opts.max_branch_length, opts.max_divergence, opts.max_gap_count);
        ug.concatenate();
    }

    // 4. Automatic insert-length estimation + Pebble paired-end repeat unwinding + scaffolding.
    let has_paired = reads.is_mate2.iter().any(|&m| m);
    let est_ins: Option<(i64, i64)> = if opts.scaffolding && has_paired {
        if let Some(ins_len) = opts.ins_length {
            if ins_len > 0 {
                let sd = opts.ins_length_sd.unwrap_or((ins_len / 10).max(10));
                Some((ins_len, sd))
            } else {
                None
            }
        } else {
            estimate_insert_length(&ug.nodes, reads, k, threads)
        }
    } else {
        None
    };

    if let Some((ins_len, sd)) = est_ins {
        for _ in 0..2 {
            let r = ug.resolve_repeats_paired(reads, ins_len, sd, opts.min_pair_count, threads);
            if r == 0 {
                break;
            }
            ug.concatenate();
        }
    }

    let mut unitigs = ug.export_unitigs();
    let min_len = opts.min_contig_lgth.unwrap_or((2 * k) as usize);

    let mut scaffold_joins = 0usize;
    if let Some((ins_len, sd)) = est_ins {
        let (s_out, joins) = scaffold_paired_end_fast(
            unitigs,
            reads,
            k,
            ins_len,
            sd,
            opts.min_pair_count,
            min_len,
            exp_cov.or(Some(exp_cov_est)),
            threads,
        );
        unitigs = s_out;
        scaffold_joins = joins;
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

/// Backward-compatible entry point operating on a borrowed slice of sorted `FlatKmer`s.
pub fn run_assembly_fast(
    k: u32,
    sorted_kmers: &[FlatKmer],
    reads: &ReadSet,
    opts: &VelvetgOpts,
) -> Result<AssemblyResult, String> {
    let fidx = FlatKmerIndex::from_sorted_flat(k, sorted_kmers);
    run_assembly_fast_soa(fidx, reads, opts, 1)
}
