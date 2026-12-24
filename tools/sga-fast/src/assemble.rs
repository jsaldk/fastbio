use crate::gzip;
use crate::kmer;
use std::collections::HashMap;

pub struct AssembleOpts {
    pub asqg_file: String,
    pub out_prefix: String,
    pub min_overlap: Option<usize>,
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

/// Directed edge between oriented vertices (v << 1 | strand), where strand 0 = fwd, 1 = rc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirEdge {
    to: usize,     // oriented target node
    ov_len: usize, // overlap length
    ext_len: usize,// length appended from target = len(target) - ov_len
    alive: bool,
}

struct StringGraph {
    /// Original vertex sequences (fwd). Oriented node id = v*2 + s.
    seqs: Vec<Vec<u8>>,
    alive: Vec<bool>,
    out_edges: Vec<Vec<DirEdge>>, // indexed by oriented node (2 * V)
}

impl StringGraph {
    #[inline]
    fn rc_node(u: usize) -> usize {
        u ^ 1
    }

    #[inline]
    fn node_seq(&self, u: usize) -> Vec<u8> {
        let v = u >> 1;
        if (u & 1) == 0 {
            self.seqs[v].clone()
        } else {
            kmer::revcomp_seq(&self.seqs[v])
        }
    }

    #[inline]
    fn node_len(&self, u: usize) -> usize {
        self.seqs[u >> 1].len()
    }

    fn add_dir_edge(&mut self, from: usize, to: usize, ov_len: usize) {
        let l_to = self.node_len(to);
        if ov_len >= l_to || ov_len >= self.node_len(from) {
            return;
        }
        let ext_len = l_to - ov_len;
        if !self.out_edges[from].iter().any(|e| e.to == to && e.ov_len == ov_len) {
            self.out_edges[from].push(DirEdge {
                to,
                ov_len,
                ext_len,
                alive: true,
            });
        }
    }

    fn sort_and_cap_edges(&mut self, max_edges: usize) {
        for es in &mut self.out_edges {
            es.sort_unstable_by_key(|e| (e.ext_len, std::cmp::Reverse(e.ov_len), e.to));
            if es.len() > max_edges {
                es.truncate(max_edges);
            }
        }
    }

    /// Myers (2005) transitive edge reduction on the bi-directed string graph.
    fn transitive_reduce(&mut self) -> usize {
        const VACANT: u8 = 0;
        const INPLAY: u8 = 1;
        const ELIMINATED: u8 = 2;

        let n2 = self.out_edges.len();
        let mut mark = vec![VACANT; n2];
        let mut to_remove: Vec<(usize, usize)> = Vec::new();

        for v in 0..n2 {
            if !self.alive[v >> 1] {
                continue;
            }
            let es = &self.out_edges[v];
            if es.len() <= 1 {
                continue;
            }
            let mut active_indices = Vec::new();
            for (ei, e) in es.iter().enumerate() {
                if e.alive && self.alive[e.to >> 1] {
                    mark[e.to] = INPLAY;
                    active_indices.push(ei);
                }
            }
            if active_indices.len() <= 1 {
                for &ei in &active_indices {
                    mark[self.out_edges[v][ei].to] = VACANT;
                }
                continue;
            }

            let longest = self.out_edges[v][*active_indices.last().unwrap()].ext_len;
            let fuzz = 10usize;

            for &ei in &active_indices {
                let w = self.out_edges[v][ei].to;
                if mark[w] != INPLAY {
                    continue;
                }
                let d_vw = self.out_edges[v][ei].ext_len;
                for ej in 0..self.out_edges[w].len() {
                    let e2 = self.out_edges[w][ej];
                    if !e2.alive || !self.alive[e2.to >> 1] {
                        continue;
                    }
                    if d_vw + e2.ext_len <= longest + fuzz {
                        if mark[e2.to] == INPLAY {
                            mark[e2.to] = ELIMINATED;
                        }
                    } else {
                        break;
                    }
                }
            }

            for &ei in &active_indices {
                let w = self.out_edges[v][ei].to;
                if mark[w] == ELIMINATED {
                    to_remove.push((v, ei));
                }
                mark[w] = VACANT;
            }
        }
        let removed = to_remove.len();
        for (v, ei) in to_remove {
            self.out_edges[v][ei].alive = false;
        }
        removed
    }

    fn compact_edges(&mut self) {
        for es in &mut self.out_edges {
            es.retain(|e| e.alive && self.alive[e.to >> 1]);
        }
    }

    fn in_degree(&self, u: usize) -> usize {
        self.out_edges[Self::rc_node(u)].len()
    }

    fn out_degree(&self, u: usize) -> usize {
        self.out_edges[u].len()
    }

    /// Compact all unambiguous linear chains into unitigs.
    fn compact_unitigs(&mut self) -> Vec<Vec<u8>> {
        self.compact_edges();
        let n_verts = self.seqs.len();
        let mut used = vec![false; n_verts];
        let mut contigs = Vec::new();

        // Start from branch nodes / dead-ends first
        for start_v in 0..n_verts {
            if !self.alive[start_v] || used[start_v] {
                continue;
            }
            let fwd = start_v * 2;
            let is_end = self.in_degree(fwd) != 1 || self.out_degree(fwd) != 1;
            if !is_end {
                continue;
            }
            // Walk forward if possible, else backward
            let mut chain: Vec<(usize, usize)> = Vec::new();
            let dir = if self.out_degree(fwd) == 1 && self.in_degree(fwd) != 1 {
                fwd
            } else if self.in_degree(fwd) == 1 && self.out_degree(fwd) != 1 {
                Self::rc_node(fwd)
            } else {
                // Isolated or multi-branch vertex: emit singleton
                used[start_v] = true;
                contigs.push(self.seqs[start_v].clone());
                continue;
            };

            let mut cur = dir;
            used[cur >> 1] = true;
            chain.push((cur, 0));

            loop {
                if self.out_degree(cur) != 1 {
                    break;
                }
                let e = self.out_edges[cur][0];
                let nxt = e.to;
                if self.in_degree(nxt) != 1 || used[nxt >> 1] {
                    break;
                }
                used[nxt >> 1] = true;
                chain.push((nxt, e.ov_len));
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

        // Remaining pure cycles
        for start_v in 0..n_verts {
            if !self.alive[start_v] || used[start_v] {
                continue;
            }
            let mut cur = start_v * 2;
            let mut chain: Vec<(usize, usize)> = Vec::new();
            used[start_v] = true;
            chain.push((cur, 0));
            while self.out_degree(cur) == 1 {
                let e = self.out_edges[cur][0];
                let nxt = e.to;
                if used[nxt >> 1] {
                    break;
                }
                used[nxt >> 1] = true;
                chain.push((nxt, e.ov_len));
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

    /// Trim short dead-end tips (in-degree 0 or out-degree 0) shorter than min_branch_len.
    fn trim_tips(&mut self, min_branch_len: usize) -> usize {
        self.compact_edges();
        let n_verts = self.seqs.len();
        let mut trimmed = 0usize;
        for v in 0..n_verts {
            if !self.alive[v] {
                continue;
            }
            let fwd = v * 2;
            let in_d = self.in_degree(fwd);
            let out_d = self.out_degree(fwd);
            if (in_d == 0 && out_d == 1) || (in_d == 1 && out_d == 0) {
                if self.seqs[v].len() < min_branch_len {
                    self.alive[v] = false;
                    trimmed += 1;
                }
            }
        }
        if trimmed > 0 {
            self.compact_edges();
        }
        trimmed
    }

    /// Pop simple 1-vertex parallel bubbles between the same source and sink.
    fn pop_bubbles(&mut self, max_div: f64) -> usize {
        self.compact_edges();
        let n2 = self.out_edges.len();
        let mut popped = 0usize;

        for u in 0..n2 {
            if !self.alive[u >> 1] || self.out_edges[u].len() < 2 {
                continue;
            }
            // Collect 1-step extensions: (target_of_mid, mid_node, mid_len)
            let mut paths: Vec<(usize, usize, usize)> = Vec::new();
            for e1 in &self.out_edges[u] {
                let m = e1.to;
                if !self.alive[m >> 1] || self.out_edges[m].len() != 1 || self.in_degree(m) != 1 {
                    continue;
                }
                let e2 = self.out_edges[m][0];
                if self.alive[e2.to >> 1] {
                    paths.push((e2.to, m, self.node_len(m)));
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
                    for k in (i + 1)..j {
                        let drop_m = paths[k].1;
                        if !self.alive[drop_m >> 1] || drop_m == keep_m || (drop_m >> 1) == (keep_m >> 1) {
                            continue;
                        }
                        let len_diff = keep_len.abs_diff(paths[k].2) as f64;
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

pub fn run(opts: &AssembleOpts) -> Result<(), String> {
    if opts.asqg_file.is_empty() {
        return Err("assemble: no ASQG file provided".to_string());
    }
    let data = gzip::read_maybe_gzip(&opts.asqg_file)
        .map_err(|e| format!("assemble: failed reading {}: {}", opts.asqg_file, e))?;
    let text = std::str::from_utf8(&data)
        .map_err(|e| format!("assemble: non-UTF8 ASQG input: {}", e))?;

    let mut id_map: HashMap<&str, usize> = HashMap::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut raw_edges: Vec<(usize, usize, usize, usize, usize, usize, usize, usize, u8)> = Vec::new();

    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VT\t") {
            let mut parts = rest.split('\t');
            if let (Some(id), Some(seq)) = (parts.next(), parts.next()) {
                let idx = seqs.len();
                id_map.insert(id, idx);
                seqs.push(seq.as_bytes().to_vec());
            }
        } else if let Some(rest) = line.strip_prefix("ED\t") {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            if toks.len() >= 9 {
                let (Some(&v1), Some(&v2)) = (id_map.get(toks[0]), id_map.get(toks[1])) else {
                    continue;
                };
                let s1: usize = toks[2].parse().unwrap_or(0);
                let e1: usize = toks[3].parse().unwrap_or(0);
                let l1: usize = toks[4].parse().unwrap_or(0);
                let s2: usize = toks[5].parse().unwrap_or(0);
                let e2: usize = toks[6].parse().unwrap_or(0);
                let l2: usize = toks[7].parse().unwrap_or(0);
                let ori: u8 = toks[8].parse().unwrap_or(0);
                let ov = e1.saturating_sub(s1) + 1;
                if let Some(min_ov) = opts.min_overlap {
                    if ov < min_ov {
                        continue;
                    }
                }
                raw_edges.push((v1, v2, s1, e1, l1, s2, e2, l2, ori));
            }
        }
    }

    let n_verts = seqs.len();
    let mut g = StringGraph {
        seqs,
        alive: vec![true; n_verts],
        out_edges: vec![Vec::new(); n_verts * 2],
    };

    for (v1, v2, s1, e1, l1, s2, e2, l2, ori) in raw_edges {
        let ov = e1.saturating_sub(s1) + 1;
        // Skip full-length containments
        if (s1 == 0 && e1 + 1 == l1) || (s2 == 0 && e2 + 1 == l2) {
            continue;
        }
        if ori == 0 {
            if s1 > 0 && e1 + 1 == l1 && s2 == 0 {
                // fwd(v1) -> fwd(v2), rc(v2) -> rc(v1)
                g.add_dir_edge(v1 * 2, v2 * 2, ov);
                g.add_dir_edge(v2 * 2 + 1, v1 * 2 + 1, ov);
            } else if s1 == 0 && s2 > 0 && e2 + 1 == l2 {
                // fwd(v2) -> fwd(v1), rc(v1) -> rc(v2)
                g.add_dir_edge(v2 * 2, v1 * 2, ov);
                g.add_dir_edge(v1 * 2 + 1, v2 * 2 + 1, ov);
            }
        } else {
            if s1 > 0 && e1 + 1 == l1 && s2 > 0 && e2 + 1 == l2 {
                // 3'-3': fwd(v1) -> rc(v2), fwd(v2) -> rc(v1)
                g.add_dir_edge(v1 * 2, v2 * 2 + 1, ov);
                g.add_dir_edge(v2 * 2, v1 * 2 + 1, ov);
            } else if s1 == 0 && s2 == 0 {
                // 5'-5': rc(v1) -> fwd(v2), rc(v2) -> fwd(v1)
                g.add_dir_edge(v1 * 2 + 1, v2 * 2, ov);
                g.add_dir_edge(v2 * 2 + 1, v1 * 2, ov);
            }
        }
    }

    g.sort_and_cap_edges(opts.max_edges);
    let tr_removed = g.transitive_reduce();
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
    // Deterministic sort: length desc, then lexicographical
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
