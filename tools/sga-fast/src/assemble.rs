use crate::gzip;
use crate::kmer;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0 ^ 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

pub struct AssembleOpts {
    pub asqg_file: String,
    pub out_prefix: String,
    pub min_overlap: Option<usize>,
    pub threads: usize,
    pub transitive_reduction: bool,
    pub max_edges: usize,
    pub bubble_rounds: usize,
    pub max_divergence: f64,
    pub cut_terminal: usize,
    pub min_branch_length: usize,
    pub verbose: bool,
}

impl Default for AssembleOpts {
    fn default() -> Self {
        Self {
            asqg_file: String::new(),
            out_prefix: "default".to_string(),
            min_overlap: None,
            threads: 1,
            transitive_reduction: false,
            max_edges: 128,
            bubble_rounds: 3,
            max_divergence: 0.05,
            cut_terminal: 10,
            min_branch_length: 150,
            verbose: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirEdge {
    to: u32,
    ov_len: u32,
    ext_len: u32,
    alive: bool,
}

struct StringGraph {
    seqs_flat: Vec<u8>,
    seq_offsets: Vec<u32>,
    alive: Vec<bool>,
    edge_offsets: Vec<u32>,
    edges: Vec<DirEdge>,
}

impl StringGraph {
    #[inline(always)]
    fn rc_node(u: usize) -> usize {
        u ^ 1
    }

    #[inline(always)]
    fn n_verts(&self) -> usize {
        self.seq_offsets.len().saturating_sub(1)
    }

    #[inline(always)]
    fn edge_slice(&self, u: usize) -> &[DirEdge] {
        let s = self.edge_offsets[u] as usize;
        let e = self.edge_offsets[u + 1] as usize;
        &self.edges[s..e]
    }

    #[inline(always)]
    fn node_slice(&self, u: usize) -> &[u8] {
        let v = u >> 1;
        let s = self.seq_offsets[v] as usize;
        let e = self.seq_offsets[v + 1] as usize;
        &self.seqs_flat[s..e]
    }

    #[inline]
    fn node_seq(&self, u: usize) -> Vec<u8> {
        let s = self.node_slice(u);
        if (u & 1) == 0 {
            s.to_vec()
        } else {
            kmer::revcomp_seq(s)
        }
    }

    #[inline(always)]
    fn node_len(&self, u: usize) -> usize {
        let v = u >> 1;
        (self.seq_offsets[v + 1] - self.seq_offsets[v]) as usize
    }

    fn sort_dedup_and_cap_edges(&mut self, max_edges: usize) {
        let n2 = self.edge_offsets.len().saturating_sub(1);
        for v in 0..n2 {
            let s = self.edge_offsets[v] as usize;
            let e = self.edge_offsets[v + 1] as usize;
            if e - s <= 1 {
                continue;
            }
            let es = &mut self.edges[s..e];
            es.sort_unstable_by_key(|ed| (ed.ext_len, std::cmp::Reverse(ed.ov_len), ed.to));
            let mut prev_to = es[0].to;
            let mut prev_ov = es[0].ov_len;
            let mut kept = 1usize;
            for i in 1..es.len() {
                if es[i].to == prev_to && es[i].ov_len == prev_ov {
                    es[i].alive = false;
                } else {
                    prev_to = es[i].to;
                    prev_ov = es[i].ov_len;
                    kept += 1;
                    if kept > max_edges {
                        es[i].alive = false;
                    }
                }
            }
        }
    }

    fn transitive_reduce(&mut self, threads: usize) -> usize {
        const VACANT: u8 = 0;
        const INPLAY: u8 = 1;
        const ELIMINATED: u8 = 2;
        const FUZZ: u32 = 10;

        let n2 = self.edge_offsets.len().saturating_sub(1);
        let n_threads = threads.max(1).min(if n2 >= 4096 { n2 } else { 1 });

        let to_remove: Vec<usize> = if n_threads <= 1 {
            let mut mark = vec![VACANT; n2];
            let mut active: Vec<usize> = Vec::with_capacity(128);
            let mut rem = Vec::new();
            for v in 0..n2 {
                if !self.alive[v >> 1] {
                    continue;
                }
                let s = self.edge_offsets[v] as usize;
                let e = self.edge_offsets[v + 1] as usize;
                if e - s <= 1 {
                    continue;
                }
                active.clear();
                for ei in s..e {
                    let ed = self.edges[ei];
                    let to = ed.to as usize;
                    if ed.alive && self.alive[to >> 1] {
                        mark[to] = INPLAY;
                        active.push(ei);
                    }
                }
                if active.len() <= 1 {
                    for &ei in &active {
                        mark[self.edges[ei].to as usize] = VACANT;
                    }
                    continue;
                }
                let longest = self.edges[*active.last().unwrap()].ext_len;
                let limit = longest.saturating_add(FUZZ);
                for &ei in &active {
                    let e1 = self.edges[ei];
                    let w = e1.to as usize;
                    if mark[w] != INPLAY {
                        continue;
                    }
                    let d_vw = e1.ext_len;
                    for e2 in self.edge_slice(w) {
                        let t2 = e2.to as usize;
                        if !e2.alive || !self.alive[t2 >> 1] {
                            continue;
                        }
                        if d_vw.saturating_add(e2.ext_len) <= limit {
                            if mark[t2] == INPLAY {
                                mark[t2] = ELIMINATED;
                            }
                        } else {
                            break;
                        }
                    }
                }
                for &ei in &active {
                    let w = self.edges[ei].to as usize;
                    if mark[w] == ELIMINATED {
                        rem.push(ei);
                    }
                    mark[w] = VACANT;
                }
            }
            rem
        } else {
            let chunk = (n2 + n_threads - 1) / n_threads;
            let alive_ref = &self.alive;
            let off_ref = &self.edge_offsets;
            let edges_ref = &self.edges;
            let mut per_t: Vec<Vec<usize>> = Vec::with_capacity(n_threads);
            std::thread::scope(|sc| {
                let mut handles = Vec::new();
                for t in 0..n_threads {
                    let vs = t * chunk;
                    let ve = (vs + chunk).min(n2);
                    if vs >= ve {
                        continue;
                    }
                    handles.push(sc.spawn(move || {
                        let mut mark = vec![VACANT; n2];
                        let mut active: Vec<usize> = Vec::with_capacity(128);
                        let mut rem = Vec::new();
                        for v in vs..ve {
                            if !alive_ref[v >> 1] {
                                continue;
                            }
                            let s = off_ref[v] as usize;
                            let e = off_ref[v + 1] as usize;
                            if e - s <= 1 {
                                continue;
                            }
                            active.clear();
                            for ei in s..e {
                                let ed = edges_ref[ei];
                                let to = ed.to as usize;
                                if ed.alive && alive_ref[to >> 1] {
                                    mark[to] = INPLAY;
                                    active.push(ei);
                                }
                            }
                            if active.len() <= 1 {
                                for &ei in &active {
                                    mark[edges_ref[ei].to as usize] = VACANT;
                                }
                                continue;
                            }
                            let longest = edges_ref[*active.last().unwrap()].ext_len;
                            let limit = longest.saturating_add(FUZZ);
                            for &ei in &active {
                                let e1 = edges_ref[ei];
                                let w = e1.to as usize;
                                if mark[w] != INPLAY {
                                    continue;
                                }
                                let d_vw = e1.ext_len;
                                let ws = off_ref[w] as usize;
                                let we = off_ref[w + 1] as usize;
                                for e2 in &edges_ref[ws..we] {
                                    let t2 = e2.to as usize;
                                    if !e2.alive || !alive_ref[t2 >> 1] {
                                        continue;
                                    }
                                    if d_vw.saturating_add(e2.ext_len) <= limit {
                                        if mark[t2] == INPLAY {
                                            mark[t2] = ELIMINATED;
                                        }
                                    } else {
                                        break;
                                    }
                                }
                            }
                            for &ei in &active {
                                let w = edges_ref[ei].to as usize;
                                if mark[w] == ELIMINATED {
                                    rem.push(ei);
                                }
                                mark[w] = VACANT;
                            }
                        }
                        rem
                    }));
                }
                for h in handles {
                    per_t.push(h.join().unwrap());
                }
            });
            let total: usize = per_t.iter().map(|v| v.len()).sum();
            let mut rem = Vec::with_capacity(total);
            for mut v in per_t {
                rem.append(&mut v);
            }
            rem
        };

        let removed = to_remove.len();
        for ei in to_remove {
            self.edges[ei].alive = false;
        }
        removed
    }

    fn compact_edges(&mut self) {
        let n2 = self.edge_offsets.len().saturating_sub(1);
        let mut write = 0usize;
        let mut new_offsets = Vec::with_capacity(n2 + 1);
        new_offsets.push(0u32);
        for v in 0..n2 {
            let s = self.edge_offsets[v] as usize;
            let e = self.edge_offsets[v + 1] as usize;
            for i in s..e {
                let ed = self.edges[i];
                if ed.alive && self.alive[(ed.to as usize) >> 1] {
                    self.edges[write] = ed;
                    write += 1;
                }
            }
            new_offsets.push(write as u32);
        }
        self.edges.truncate(write);
        self.edge_offsets = new_offsets;
    }

    #[inline(always)]
    fn in_degree(&self, u: usize) -> usize {
        let rc = Self::rc_node(u);
        (self.edge_offsets[rc + 1] - self.edge_offsets[rc]) as usize
    }

    #[inline(always)]
    fn out_degree(&self, u: usize) -> usize {
        (self.edge_offsets[u + 1] - self.edge_offsets[u]) as usize
    }

    fn compact_unitigs(&mut self) -> Vec<Vec<u8>> {
        self.compact_edges();
        let n_verts = self.n_verts();
        let mut used = vec![false; n_verts];
        let mut contigs = Vec::new();

        for start_v in 0..n_verts {
            if !self.alive[start_v] || used[start_v] {
                continue;
            }
            let fwd = start_v * 2;
            let is_end = self.in_degree(fwd) != 1 || self.out_degree(fwd) != 1;
            if !is_end {
                continue;
            }
            let mut chain: Vec<(usize, usize)> = Vec::new();
            let dir = if self.out_degree(fwd) == 1 && self.in_degree(fwd) != 1 {
                fwd
            } else if self.in_degree(fwd) == 1 && self.out_degree(fwd) != 1 {
                Self::rc_node(fwd)
            } else {
                used[start_v] = true;
                contigs.push(self.node_seq(fwd));
                continue;
            };

            let mut cur = dir;
            used[cur >> 1] = true;
            chain.push((cur, 0));

            loop {
                if self.out_degree(cur) != 1 {
                    break;
                }
                let e = self.edge_slice(cur)[0];
                let nxt = e.to as usize;
                if self.in_degree(nxt) != 1 || used[nxt >> 1] {
                    break;
                }
                used[nxt >> 1] = true;
                chain.push((nxt, e.ov_len as usize));
                cur = nxt;
            }

            let mut seq = self.node_seq(chain[0].0);
            for &(u, ov) in &chain[1..] {
                let s = self.node_seq(u);
                if ov < s.len() {
                    seq.extend_from_slice(&s[ov..]);
                }
            }
            contigs.push(seq);
        }

        for start_v in 0..n_verts {
            if !self.alive[start_v] || used[start_v] {
                continue;
            }
            let mut cur = start_v * 2;
            let mut chain: Vec<(usize, usize)> = Vec::new();
            used[start_v] = true;
            chain.push((cur, 0));
            while self.out_degree(cur) == 1 {
                let e = self.edge_slice(cur)[0];
                let nxt = e.to as usize;
                if used[nxt >> 1] {
                    break;
                }
                used[nxt >> 1] = true;
                chain.push((nxt, e.ov_len as usize));
                cur = nxt;
            }
            let mut seq = self.node_seq(chain[0].0);
            for &(u, ov) in &chain[1..] {
                let s = self.node_seq(u);
                if ov < s.len() {
                    seq.extend_from_slice(&s[ov..]);
                }
            }
            contigs.push(seq);
        }

        contigs
    }

    fn trim_tips(&mut self, min_branch_len: usize) -> usize {
        let n_verts = self.n_verts();
        let mut trimmed = 0usize;
        for v in 0..n_verts {
            if !self.alive[v] {
                continue;
            }
            let fwd = v * 2;
            let in_d = self.in_degree(fwd);
            let out_d = self.out_degree(fwd);
            if ((in_d == 0 && out_d == 1) || (in_d == 1 && out_d == 0))
                && self.node_len(fwd) < min_branch_len
            {
                self.alive[v] = false;
                trimmed += 1;
            }
        }
        if trimmed > 0 {
            self.compact_edges();
        }
        trimmed
    }

    fn pop_bubbles(&mut self, max_div: f64) -> usize {
        let n2 = self.edge_offsets.len().saturating_sub(1);
        let mut popped = 0usize;

        for u in 0..n2 {
            if !self.alive[u >> 1] || self.out_degree(u) < 2 {
                continue;
            }
            let mut paths: Vec<(usize, usize, usize)> = Vec::new();
            for e1 in self.edge_slice(u) {
                let m = e1.to as usize;
                if !self.alive[m >> 1] || self.out_degree(m) != 1 || self.in_degree(m) != 1 {
                    continue;
                }
                let e2 = self.edge_slice(m)[0];
                let t2 = e2.to as usize;
                if self.alive[t2 >> 1] {
                    paths.push((t2, m, self.node_len(m)));
                }
            }
            if paths.len() < 2 {
                continue;
            }
            paths.sort_unstable_by_key(|p| p.0);
            let mut i = 0;
            while i < paths.len() {
                let mut j = i + 1;
                while j < paths.len() && paths[j].0 == paths[i].0 {
                    j += 1;
                }
                if j - i >= 2 {
                    let keep_m = paths[i].1;
                    let keep_len = paths[i].2;
                    for &(_, drop_m, drop_len) in &paths[(i + 1)..j] {
                        if !self.alive[drop_m >> 1]
                            || drop_m == keep_m
                            || (drop_m >> 1) == (keep_m >> 1)
                        {
                            continue;
                        }
                        let len_diff = keep_len.abs_diff(drop_len) as f64;
                        if len_diff / (keep_len.max(1) as f64) <= max_div {
                            self.alive[drop_m >> 1] = false;
                            popped += 1;
                        }
                    }
                }
                i = j;
            }
        }
        if popped > 0 {
            self.compact_edges();
        }
        popped
    }
}

#[inline(always)]
fn parse_paired_rid(id: &[u8]) -> Option<usize> {
    let n = id.len();
    if n < 4 || id[0] != b'r' || id[n - 2] != b'/' {
        return None;
    }
    let mate = match id[n - 1] {
        b'1' => 0usize,
        b'2' => 1usize,
        _ => return None,
    };
    let mut v = 0usize;
    for &b in &id[1..n - 2] {
        let d = b.wrapping_sub(b'0');
        if d >= 10 {
            return None;
        }
        v = v.wrapping_mul(10).wrapping_add(d as usize);
    }
    Some((v << 1) | mate)
}

#[inline(always)]
fn next_tok<'a>(data: &'a [u8], pos: &mut usize, end: usize) -> Option<&'a [u8]> {
    let mut i = *pos;
    while i < end && (data[i] == b' ' || data[i] == b'\t') {
        i += 1;
    }
    if i >= end {
        *pos = end;
        return None;
    }
    let start = i;
    while i < end && data[i] != b' ' && data[i] != b'\t' {
        i += 1;
    }
    *pos = i;
    Some(&data[start..i])
}

#[inline(always)]
fn parse_uint_at(data: &[u8], pos: &mut usize, end: usize) -> usize {
    let mut i = *pos;
    while i < end && (data[i] == b' ' || data[i] == b'\t') {
        i += 1;
    }
    let mut v = 0usize;
    while i < end {
        let d = data[i].wrapping_sub(b'0');
        if d < 10 {
            v = v.wrapping_mul(10).wrapping_add(d as usize);
            i += 1;
        } else {
            break;
        }
    }
    *pos = i;
    v
}

#[inline(always)]
fn find_nl(data: &[u8], start: usize) -> usize {
    let mut i = start;
    let n = data.len();
    while i < n && data[i] != b'\n' {
        i += 1;
    }
    i
}

#[inline]
fn parse_ed_block(
    data: &[u8],
    min_ov: Option<usize>,
    all_paired: bool,
    pair_lut: &[u32],
    id_map: Option<&FxHashMap<Vec<u8>, u32>>,
    seq_offsets: &[u32],
    out_edges: &mut Vec<(u32, u32, u32)>,
) {
    let n_bytes = data.len();
    let mut cursor = 0usize;
    let mut last_id1: &[u8] = &[];
    let mut last_v1: usize = usize::MAX;

    while cursor < n_bytes {
        let nl = find_nl(data, cursor);
        let line_end = if nl > cursor && data[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        if line_end - cursor >= 4
            && data[cursor] == b'E'
            && data[cursor + 1] == b'D'
            && data[cursor + 2] == b'\t'
        {
            let mut p = cursor + 3;
            let (Some(id1), Some(id2)) =
                (next_tok(data, &mut p, line_end), next_tok(data, &mut p, line_end))
            else {
                cursor = nl + 1;
                continue;
            };
            let s1 = parse_uint_at(data, &mut p, line_end);
            let e1 = parse_uint_at(data, &mut p, line_end);
            let l1 = parse_uint_at(data, &mut p, line_end);
            let s2 = parse_uint_at(data, &mut p, line_end);
            let e2 = parse_uint_at(data, &mut p, line_end);
            let l2 = parse_uint_at(data, &mut p, line_end);
            let ov = e1.saturating_sub(s1) + 1;
            if let Some(m) = min_ov {
                if ov < m {
                    cursor = nl + 1;
                    continue;
                }
            }
            if (s1 == 0 && e1 + 1 == l1) || (s2 == 0 && e2 + 1 == l2) {
                cursor = nl + 1;
                continue;
            }
            let ori = parse_uint_at(data, &mut p, line_end);

            let v1 = if id1 == last_id1 && last_v1 != usize::MAX {
                last_v1
            } else {
                let found = if all_paired {
                    parse_paired_rid(id1)
                        .and_then(|pid| pair_lut.get(pid).copied())
                        .filter(|&x| x != u32::MAX)
                } else {
                    id_map.and_then(|m| m.get(id1).copied())
                };
                let Some(v1u) = found else {
                    cursor = nl + 1;
                    continue;
                };
                last_id1 = id1;
                last_v1 = v1u as usize;
                last_v1
            };
            let v2_opt = if all_paired {
                parse_paired_rid(id2)
                    .and_then(|pid| pair_lut.get(pid).copied())
                    .filter(|&x| x != u32::MAX)
            } else {
                id_map.and_then(|m| m.get(id2).copied())
            };
            let Some(v2u) = v2_opt else {
                cursor = nl + 1;
                continue;
            };
            let v2 = v2u as usize;

            let (f1, t1, f2, t2) = if ori == 0 {
                if s1 > 0 && e1 + 1 == l1 && s2 == 0 {
                    (v1 * 2, v2 * 2, v2 * 2 + 1, v1 * 2 + 1)
                } else if s1 == 0 && s2 > 0 && e2 + 1 == l2 {
                    (v2 * 2, v1 * 2, v1 * 2 + 1, v2 * 2 + 1)
                } else {
                    cursor = nl + 1;
                    continue;
                }
            } else if s1 > 0 && e1 + 1 == l1 && s2 > 0 && e2 + 1 == l2 {
                (v1 * 2, v2 * 2 + 1, v2 * 2, v1 * 2 + 1)
            } else if s1 == 0 && s2 == 0 {
                (v1 * 2 + 1, v2 * 2, v2 * 2 + 1, v1 * 2)
            } else {
                cursor = nl + 1;
                continue;
            };

            let l_f1 = (seq_offsets[(f1 >> 1) + 1] - seq_offsets[f1 >> 1]) as usize;
            let l_t1 = (seq_offsets[(t1 >> 1) + 1] - seq_offsets[t1 >> 1]) as usize;
            if ov < l_f1 && ov < l_t1 {
                let ovu = ov as u32;
                out_edges.push((f1 as u32, t1 as u32, ovu));
                out_edges.push((f2 as u32, t2 as u32, ovu));
            }
        }
        cursor = nl + 1;
    }
}

fn parse_vt_block(
    data: &[u8],
    seqs_flat: &mut Vec<u8>,
    seq_offsets: &mut Vec<u32>,
    pair_lut: &mut Vec<u32>,
    all_paired: &mut bool,
    id_map: &mut Option<FxHashMap<Vec<u8>, u32>>,
    paired_ids: &mut Vec<usize>,
) -> usize {
    let n_bytes = data.len();
    let mut cursor = 0usize;
    while cursor < n_bytes {
        let nl = find_nl(data, cursor);
        let line_end = if nl > cursor && data[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        if line_end - cursor >= 4 {
            let b0 = data[cursor];
            let b1 = data[cursor + 1];
            let b2 = data[cursor + 2];
            if b0 == b'V' && b1 == b'T' && b2 == b'\t' {
                let mut p = cursor + 3;
                if let (Some(id), Some(seq)) =
                    (next_tok(data, &mut p, line_end), next_tok(data, &mut p, line_end))
                {
                    let idx = (seq_offsets.len() - 1) as u32;
                    if *all_paired {
                        if let Some(pid) = parse_paired_rid(id) {
                            if pid < 16_000_000 {
                                if pid >= pair_lut.len() {
                                    pair_lut.resize(pid + 1, u32::MAX);
                                }
                                pair_lut[pid] = idx;
                                paired_ids.push(pid);
                            } else {
                                *all_paired = false;
                            }
                        } else {
                            *all_paired = false;
                        }
                        if !*all_paired {
                            let mut m = FxHashMap::default();
                            for (i, &prev_pid) in paired_ids.iter().enumerate() {
                                let mate = if (prev_pid & 1) == 0 { b'1' } else { b'2' };
                                let key = format!("r{}/{}", prev_pid >> 1, mate as char);
                                m.insert(key.into_bytes(), i as u32);
                            }
                            m.insert(id.to_vec(), idx);
                            *id_map = Some(m);
                        }
                    } else if let Some(m) = id_map.as_mut() {
                        m.insert(id.to_vec(), idx);
                    }
                    seqs_flat.extend_from_slice(seq);
                    seq_offsets.push(seqs_flat.len() as u32);
                }
            } else if b0 == b'E' && b1 == b'D' && b2 == b'\t' {
                return cursor;
            }
        }
        cursor = nl + 1;
    }
    n_bytes
}

fn build_csr(n_verts: usize, seq_offsets: &[u32], flat_edges: &[(u32, u32, u32)]) -> (Vec<u32>, Vec<DirEdge>) {
    let n2 = n_verts * 2;
    let mut counts = vec![0u32; n2];
    for &(from, _, _) in flat_edges {
        counts[from as usize] += 1;
    }
    let mut edge_offsets = vec![0u32; n2 + 1];
    for i in 0..n2 {
        edge_offsets[i + 1] = edge_offsets[i] + counts[i];
    }
    let mut cursor = edge_offsets[..n2].to_vec();
    let mut edges = vec![
        DirEdge {
            to: 0,
            ov_len: 0,
            ext_len: 0,
            alive: false,
        };
        flat_edges.len()
    ];
    for &(from, to, ov) in flat_edges {
        let dst = cursor[from as usize] as usize;
        cursor[from as usize] += 1;
        let l_to = seq_offsets[(to as usize >> 1) + 1] - seq_offsets[to as usize >> 1];
        edges[dst] = DirEdge {
            to,
            ov_len: ov,
            ext_len: l_to - ov,
            alive: true,
        };
    }
    (edge_offsets, edges)
}

pub fn run(opts: &AssembleOpts) -> Result<(), String> {
    if opts.asqg_file.is_empty() {
        return Err("assemble: no ASQG file provided".to_string());
    }
    let raw = std::fs::read(&opts.asqg_file)
        .map_err(|e| format!("assemble: failed reading {}: {}", opts.asqg_file, e))?;

    let mut seqs_flat: Vec<u8> = Vec::with_capacity(65536 * 100);
    let mut seq_offsets: Vec<u32> = Vec::with_capacity(65536);
    seq_offsets.push(0);
    let mut pair_lut: Vec<u32> = Vec::new();
    let mut all_paired = true;
    let mut id_map: Option<FxHashMap<Vec<u8>, u32>> = None;
    let mut paired_ids: Vec<usize> = Vec::new();
    let min_ov = opts.min_overlap;

    let flat_edges: Vec<(u32, u32, u32)> = if let Some(members) = gzip::read_raw_and_scan_sg(&raw) {
        let m0 = gzip::inflate_sg_member(members[0].0, members[0].1, members[0].2)
            .map_err(|e| format!("assemble: inflate member 0 failed: {}", e))?;
        let ed_start0 = parse_vt_block(
            &m0,
            &mut seqs_flat,
            &mut seq_offsets,
            &mut pair_lut,
            &mut all_paired,
            &mut id_map,
            &mut paired_ids,
        );
        let mut edges0 = Vec::new();
        if ed_start0 < m0.len() {
            parse_ed_block(
                &m0[ed_start0..],
                min_ov,
                all_paired,
                &pair_lut,
                id_map.as_ref(),
                &seq_offsets,
                &mut edges0,
            );
        }

        // Check if remaining members are pure ED blocks (true for all sga-fast outputs).
        let ed_members = &members[1..];
        let n_threads = opts.threads.max(1).min(ed_members.len().max(1));
        if n_threads > 1 && !ed_members.is_empty() {
            let next_idx = AtomicUsize::new(0);
            let mut per_t: Vec<Result<Vec<(u32, u32, u32)>, String>> = Vec::with_capacity(n_threads);
            let pair_ref = &pair_lut;
            let id_ref = id_map.as_ref();
            let off_ref = &seq_offsets;
            let next_ref = &next_idx;

            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(n_threads);
                for _ in 0..n_threads {
                    handles.push(sc.spawn(move || -> Result<Vec<(u32, u32, u32)>, String> {
                        let mut local = Vec::new();
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= ed_members.len() {
                                break;
                            }
                            let (m, poff, hint) = ed_members[idx];
                            let buf = gzip::inflate_sg_member(m, poff, hint)
                                .map_err(|e| format!("assemble: inflate member failed: {}", e))?;
                            parse_ed_block(
                                &buf, min_ov, all_paired, pair_ref, id_ref, off_ref, &mut local,
                            );
                        }
                        Ok(local)
                    }));
                }
                for h in handles {
                    per_t.push(h.join().unwrap());
                }
            });

            let mut total = edges0.len();
            let mut parts = Vec::with_capacity(per_t.len());
            for r in per_t {
                let v = r?;
                total += v.len();
                parts.push(v);
            }
            edges0.reserve(total - edges0.len());
            for mut v in parts {
                edges0.append(&mut v);
            }
        } else {
            for &(m, poff, hint) in ed_members {
                let buf = gzip::inflate_sg_member(m, poff, hint)
                    .map_err(|e| format!("assemble: inflate member failed: {}", e))?;
                parse_ed_block(
                    &buf,
                    min_ov,
                    all_paired,
                    &pair_lut,
                    id_map.as_ref(),
                    &seq_offsets,
                    &mut edges0,
                );
            }
        }
        edges0
    } else {
        let data = if gzip::is_gzip(&raw) {
            gzip::decompress_gzip(&raw)
                .map_err(|e| format!("assemble: failed decompressing {}: {}", opts.asqg_file, e))?
        } else {
            raw
        };
        let ed_start = parse_vt_block(
            &data,
            &mut seqs_flat,
            &mut seq_offsets,
            &mut pair_lut,
            &mut all_paired,
            &mut id_map,
            &mut paired_ids,
        );
        let mut edges = Vec::with_capacity(data.len() / 24);
        if ed_start < data.len() {
            parse_ed_block(
                &data[ed_start..],
                min_ov,
                all_paired,
                &pair_lut,
                id_map.as_ref(),
                &seq_offsets,
                &mut edges,
            );
        }
        edges
    };

    let n_verts = seq_offsets.len() - 1;
    let (edge_offsets, edges) = build_csr(n_verts, &seq_offsets, &flat_edges);
    drop(flat_edges);

    let mut g = StringGraph {
        seqs_flat,
        seq_offsets,
        alive: vec![true; n_verts],
        edge_offsets,
        edges,
    };

    g.sort_dedup_and_cap_edges(opts.max_edges);
    let tr_removed = g.transitive_reduce(opts.threads);
    g.compact_edges();

    let mut tips_removed = 0usize;
    for _ in 0..opts.cut_terminal {
        let r = g.trim_tips(opts.min_branch_length);
        tips_removed += r;
        if r == 0 {
            break;
        }
    }

    let mut bubbles_removed = 0usize;
    for _ in 0..opts.bubble_rounds {
        let r = g.pop_bubbles(opts.max_divergence);
        bubbles_removed += r;
        if r == 0 {
            break;
        }
    }

    let mut contigs = g.compact_unitigs();
    contigs.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

    let out_fa = format!("{}-contigs.fa", opts.out_prefix);
    let mut out = Vec::with_capacity(contigs.iter().map(|c| c.len() + 24).sum());
    for (i, c) in contigs.iter().enumerate() {
        let hdr = format!(">contig-{} {}\n", i, c.len());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(c);
        out.push(b'\n');
    }
    std::fs::write(&out_fa, &out)
        .map_err(|e| format!("assemble: failed writing {}: {}", out_fa, e))?;

    if opts.verbose {
        let total_bp: usize = contigs.iter().map(|c| c.len()).sum();
        let max_len = contigs.first().map(|c| c.len()).unwrap_or(0);
        eprintln!(
            "assemble: {} vertices, tr_removed={}, tips={}, bubbles={} -> {} contigs, {} bp, max={} bp ({})",
            n_verts, tr_removed, tips_removed, bubbles_removed, contigs.len(), total_bp, max_len, out_fa
        );
    }
    Ok(())
}
