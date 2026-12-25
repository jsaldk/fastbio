//! Distance matrix, exact Neighbor-Joining, midpoint rooting, and bitset ET scoring.

use crate::matrices::{SubMatrix, BLOSUM62, EXT_IDX, GAP_IDX, GONNET, UNK_IDX};
use crate::simd::{score_pairs_batch_i32, transpose_seqs, MatI8, BATCH_STRIDE};

const BLOSUM62_I8: MatI8 = MatI8::from_i32(&BLOSUM62.scores_i32);
const GONNET_I8: MatI8 = MatI8::from_i32(&GONNET.scores_i32);

/// Reusable scratch buffers for scoring one sampled tree with zero repeated heap churn.
pub struct TreeScratch {
    aln_len: usize,
    n_words: usize,
    /// Sample sequences with leading/trailing GAP converted to EXT (`n_seq * aln_len`).
    seqs: Vec<u8>,
    /// Transposed column-major sample sequences for SIMD pair scoring (`aln_len * 64`).
    seqs_t: Vec<u8>,
    /// Batched integer substitution score sums (`n_seq * 64`).
    pair_scores: Vec<i32>,
    /// Batched aligned column counts (`n_seq * 64`).
    pair_aligned: Vec<u32>,
    /// Per-sequence self scores.
    self_scores: Vec<f64>,
    /// Dense symmetric distance matrix (`n_seq * n_seq`), NaN denotes invalid distance.
    dist: Vec<f64>,
    /// Reusable compact distance matrix for NJ (`max_nodes * max_nodes`).
    nj_dist: Vec<f64>,
    /// Reusable active node index list for NJ agglomeration.
    nj_active: Vec<usize>,
    /// Active sequence indices during invalid-sequence pruning and NJ agglomeration.
    active: Vec<usize>,
    /// Row sums for active nodes in NJ.
    row_sum: Vec<f64>,
    /// Tree arena: `0..m` are leaves, `m..` are internal nodes.
    left: Vec<usize>,
    right: Vec<usize>,
    v_left: Vec<f64>,
    v_right: Vec<f64>,
    is_leaf: Vec<bool>,
    /// Conserved residue per node (`n_nodes * aln_len`), `u8::MAX` means not conserved.
    conserved: Vec<u8>,
    /// Bitset of backtrace positions per node (`n_nodes * n_words`).
    backtrace: Vec<u64>,
    /// Sorted distances of internal nodes with at least one internal child.
    node_dists: Vec<f64>,
    /// Reusable partition node list.
    partition: Vec<usize>,
    /// Bitset scratch vectors for trace computation.
    traced: Vec<u64>,
    seen_once: Vec<u64>,
    seen_twice: Vec<u64>,
    ref_mask: Vec<u64>,
    /// First tree level at which each ungapped ref position entered the trace.
    first_level: Vec<u32>,
    /// Path scratch for midpoint rooting (`0 = left, 1 = right`).
    p1: Vec<u8>,
    p2: Vec<u8>,
}

impl TreeScratch {
    pub fn new(max_seqs: usize, aln_len: usize, query_cols: &[usize]) -> Self {
        let n_words = aln_len.div_ceil(64);
        let max_nodes = 2 * max_seqs;
        let mut ref_mask = vec![0u64; n_words];
        for &col in query_cols {
            ref_mask[col >> 6] |= 1u64 << (col & 63);
        }
        Self {
            aln_len,
            n_words,
            seqs: Vec::with_capacity(max_seqs * aln_len),
            seqs_t: Vec::with_capacity(aln_len * BATCH_STRIDE),
            pair_scores: Vec::with_capacity(max_seqs * BATCH_STRIDE),
            pair_aligned: Vec::with_capacity(max_seqs * BATCH_STRIDE),
            self_scores: Vec::with_capacity(max_seqs),
            dist: Vec::with_capacity(max_seqs * max_seqs),
            nj_dist: Vec::with_capacity(max_nodes * max_nodes),
            nj_active: Vec::with_capacity(max_seqs),
            active: Vec::with_capacity(max_seqs),
            row_sum: Vec::with_capacity(max_nodes),
            left: Vec::with_capacity(max_nodes),
            right: Vec::with_capacity(max_nodes),
            v_left: Vec::with_capacity(max_nodes),
            v_right: Vec::with_capacity(max_nodes),
            is_leaf: Vec::with_capacity(max_nodes),
            conserved: Vec::with_capacity(max_nodes * aln_len),
            backtrace: Vec::with_capacity(max_nodes * n_words),
            node_dists: Vec::with_capacity(max_nodes),
            partition: Vec::with_capacity(max_nodes),
            traced: vec![0u64; n_words],
            seen_once: vec![0u64; n_words],
            seen_twice: vec![0u64; n_words],
            ref_mask,
            first_level: vec![u32::MAX; query_cols.len()],
            p1: Vec::with_capacity(max_seqs),
            p2: Vec::with_capacity(max_seqs),
        }
    }

    /// Build a tree from `sample_seqs` (sequence 0 MUST be the query reference) using `sm`
    /// and write relative trace depths (length `query_cols.len()`) into `out_depth`.
    ///
    /// Returns `true` on success, `false` if >25% of sequences were eliminated due to
    /// invalid pairwise distances (triggering fallback to the next substitution matrix).
    pub fn run_tree(
        &mut self,
        sample_seqs: &[&[u8]],
        sm: &SubMatrix,
        max_coverage: f64,
        query_cols: &[usize],
        out_depth: &mut [f64],
    ) -> bool {
        self.run_tree_with_pairs(sample_seqs, sm, max_coverage, query_cols, out_depth, None)
    }

    pub(crate) fn run_tree_with_pairs(
        &mut self,
        sample_seqs: &[&[u8]],
        sm: &SubMatrix,
        max_coverage: f64,
        query_cols: &[usize],
        out_depth: &mut [f64],
        pairs: Option<&[[i32; 2]]>,
    ) -> bool {
        let m_init = sample_seqs.len();
        let l = self.aln_len;
        if m_init < 2 {
            return false;
        }

        // Copy sequences and convert leading/trailing GAP ('-') to EXT ('.').
        self.seqs.clear();
        self.seqs.reserve(m_init * l);
        for &src in sample_seqs {
            debug_assert_eq!(src.len(), l);
            let start = self.seqs.len();
            self.seqs.extend_from_slice(src);
            let dst = &mut self.seqs[start..start + l];
            for b in dst.iter_mut() {
                if *b == GAP_IDX {
                    *b = EXT_IDX;
                } else {
                    break;
                }
            }
            for b in dst.iter_mut().rev() {
                if *b == GAP_IDX {
                    *b = EXT_IDX;
                } else {
                    break;
                }
            }
        }

        // Compute pairwise distances with substitution matrix `sm`.
        self.self_scores.clear();
        self.self_scores.resize(m_init, 0.0);
        if sm.is_int {
            let s_i32 = &sm.scores_i32;
            for i in 0..m_init {
                let si = &self.seqs[i * l..(i + 1) * l];
                let mut acc = 0i32;
                for &r in si {
                    if r < GAP_IDX {
                        let ri = r as usize;
                        acc += s_i32[ri * 24 + ri];
                    }
                }
                self.self_scores[i] = acc as f64;
            }
        } else {
            let s_f64 = &sm.scores;
            for i in 0..m_init {
                let si = &self.seqs[i * l..(i + 1) * l];
                let mut acc = 0.0f64;
                for &r in si {
                    if r < GAP_IDX {
                        let ri = r as usize;
                        acc += s_f64[ri * 24 + ri];
                    }
                }
                self.self_scores[i] = acc;
            }
        }

        self.dist.clear();
        self.dist.resize(m_init * m_init, 0.0);
        let expected = sm.expected;
        let simd_mat = if pairs.is_none() && sm.is_int && m_init <= BATCH_STRIDE {
            match sm.name {
                "blosum62" => Some(&BLOSUM62_I8),
                "gonnet" => Some(&GONNET_I8),
                _ => None,
            }
        } else {
            None
        };
        if let Some(mat_i8) = simd_mat {
            transpose_seqs(&self.seqs, m_init, l, &mut self.seqs_t);
            self.pair_scores.clear();
            self.pair_scores.resize(m_init * BATCH_STRIDE, 0);
            self.pair_aligned.clear();
            self.pair_aligned.resize(m_init * BATCH_STRIDE, 0);
            score_pairs_batch_i32(
                &self.seqs,
                &self.seqs_t,
                m_init,
                l,
                (&sm.scores_i32, mat_i8),
                &mut self.pair_scores,
                &mut self.pair_aligned,
            );
            for i in 0..m_init {
                let self_i = self.self_scores[i];
                let row_out = i * BATCH_STRIDE;
                for j in (i + 1)..m_init {
                    let score = self.pair_scores[row_out + j] as f64;
                    let aligned_len = self.pair_aligned[row_out + j] as usize;
                    let score_min = aligned_len as f64 * expected;
                    let score_max = 0.5 * (self_i + self.self_scores[j]);
                    let score_diff = score_max - score_min;
                    let score_eff = score - score_min;
                    let d = if score_eff < 1e-6 || score_diff <= 0.0 {
                        f64::NAN
                    } else {
                        -(score_eff / score_diff).ln()
                    };
                    self.dist[i * m_init + j] = d;
                    self.dist[j * m_init + i] = d;
                }
            }
        } else {
            let mut pair = 0;
            for i in 0..m_init {
                let si = &self.seqs[i * l..(i + 1) * l];
                let self_i = self.self_scores[i];
                for j in (i + 1)..m_init {
                    let sj = &self.seqs[j * l..(j + 1) * l];
                    let (score, aligned_len) = if let Some(scores) = pairs {
                        let [sum, n] = scores[pair];
                        pair += 1;
                        (f64::from(sum), n as usize)
                    } else if sm.is_int {
                        pair_score_i32(si, sj, &sm.scores_i32)
                    } else {
                        pair_score_f64(si, sj, &sm.scores)
                    };
                    let score_min = aligned_len as f64 * expected;
                    let score_max = 0.5 * (self_i + self.self_scores[j]);
                    let score_diff = score_max - score_min;
                    let score_eff = score - score_min;
                    let d = if score_eff < 1e-6 || score_diff <= 0.0 {
                        f64::NAN
                    } else {
                        -(score_eff / score_diff).ln()
                    };
                    self.dist[i * m_init + j] = d;
                    self.dist[j * m_init + i] = d;
                }
            }
        }

        // Iteratively remove the non-ref sequence with the most invalid distances.
        self.active.clear();
        self.active.extend(0..m_init);
        loop {
            let mut worst_pos = usize::MAX;
            let mut worst_cnt = 0usize;
            for (pos, &seq_i) in self.active.iter().enumerate() {
                if seq_i == 0 {
                    continue; // Never remove reference sequence.
                }
                let row = seq_i * m_init;
                let mut cnt = 0usize;
                for &seq_j in &self.active {
                    if self.dist[row + seq_j].is_nan() {
                        cnt += 1;
                    }
                }
                if cnt > worst_cnt {
                    worst_cnt = cnt;
                    worst_pos = pos;
                }
            }
            if worst_pos == usize::MAX {
                break;
            }
            self.active.remove(worst_pos);
        }

        let m = self.active.len();
        if (m as f64) < (m_init as f64) * 0.75 || m < 2 {
            return false;
        }

        // Find the most distant pair among remaining active sequences.
        let mut far_a = 0usize;
        let mut far_b = 1usize;
        let mut far_d = -10_000.0f64;
        for (ai, &si) in self.active.iter().enumerate() {
            for (aj, &sj) in self.active.iter().enumerate() {
                if ai == aj {
                    continue;
                }
                let d = self.dist[si * m_init + sj];
                if d > far_d {
                    far_d = d;
                    far_a = ai;
                    far_b = aj;
                }
            }
        }

        // Build compact m x m distance matrix for NJ (max size 2*m - 1 for internal nodes).
        let max_nodes = 2 * m - 1;
        self.nj_dist.clear();
        self.nj_dist.resize(max_nodes * max_nodes, 0.0);
        let nj_dist = &mut self.nj_dist;
        for (i, &si) in self.active.iter().enumerate() {
            for (j, &sj) in self.active.iter().enumerate() {
                nj_dist[i * max_nodes + j] = self.dist[si * m_init + sj];
            }
        }

        // Initialize tree arena with leaves 0..m.
        self.left.clear();
        self.right.clear();
        self.v_left.clear();
        self.v_right.clear();
        self.is_leaf.clear();
        self.left.resize(max_nodes, 0);
        self.right.resize(max_nodes, 0);
        self.v_left.resize(max_nodes, 0.0);
        self.v_right.resize(max_nodes, 0.0);
        self.is_leaf.resize(max_nodes, false);
        for i in 0..m {
            self.is_leaf[i] = true;
        }

        // NJ agglomeration using active node indices.
        self.nj_active.clear();
        self.nj_active.extend(0..m);
        let nj_active = &mut self.nj_active;
        self.row_sum.clear();
        self.row_sum.resize(max_nodes, 0.0);
        let mut next_node = m;

        while nj_active.len() > 1 {
            let n = nj_active.len();
            // Compute exact row sums over currently active nodes.
            for &u in nj_active.iter() {
                let row = u * max_nodes;
                let mut s = 0.0f64;
                for &v in nj_active.iter() {
                    s += nj_dist[row + v];
                }
                self.row_sum[u] = s;
            }

            // Pick minimum Q-criterion pair (matching NJ.java tie-break).
            let nf = n as f64 - 2.0;
            let mut min_q = 1e30f64;
            let mut best_d = 1e30f64;
            let mut best_i = 0usize;
            let mut best_j = 1usize;
            for i in 0..n {
                let u = nj_active[i];
                let ru = self.row_sum[u];
                let row = u * max_nodes;
                for (j, &v) in nj_active.iter().enumerate().take(n).skip(i + 1) {
                    let d = nj_dist[row + v];
                    let q = nf * d - ru - self.row_sum[v];
                    if q < min_q || (d < best_d && (min_q - q).abs() < 1e-7) {
                        min_q = q;
                        best_d = d;
                        best_i = i;
                        best_j = j;
                    }
                }
            }

            let u = nj_active[best_i];
            let v = nj_active[best_j];
            let d_uv = nj_dist[u * max_nodes + v];
            let (vl, vr) = if n > 2 {
                let diff = ((self.row_sum[u] - self.row_sum[v]) / nf) * 0.5;
                (d_uv * 0.5 + diff, d_uv * 0.5 - diff)
            } else {
                (d_uv * 0.5, d_uv * 0.5)
            };

            let w = next_node;
            next_node += 1;
            self.left[w] = u;
            self.right[w] = v;
            self.v_left[w] = vl;
            self.v_right[w] = vr;

            // Remove u, v (higher index first to match Java remove(i); remove(j-1)).
            nj_active.remove(best_j);
            nj_active.remove(best_i);

            // Compute distances from w to remaining active nodes (lambda = 0.5).
            for &k in nj_active.iter() {
                let dk = 0.5 * nj_dist[u * max_nodes + k]
                    + 0.5 * nj_dist[v * max_nodes + k]
                    - 0.5 * vl
                    - 0.5 * vr;
                nj_dist[w * max_nodes + k] = dk;
                nj_dist[k * max_nodes + w] = dk;
            }
            nj_dist[w * max_nodes + w] = 0.0;
            nj_active.push(w);
        }

        let root = nj_active[0];
        let n_nodes = next_node;

        // Midpoint rooting between far_a and far_b (exact Tree.rootMidTree).
        if m > 2 && far_a != far_b {
            self.root_mid_tree(root, far_a, far_b);
        }

        // Compute conserved residues and backtrace bitsets bottom-up from the rooted tree.
        let nw = self.n_words;
        self.conserved.clear();
        self.conserved.resize(n_nodes * l, u8::MAX);
        self.backtrace.clear();
        self.backtrace.resize(n_nodes * nw, 0u64);

        // Initialize leaf conserved arrays (non-gap, non-ext residues).
        for (leaf_idx, &orig_seq_idx) in self.active.iter().enumerate() {
            let src = &self.seqs[orig_seq_idx * l..(orig_seq_idx + 1) * l];
            let dst = &mut self.conserved[leaf_idx * l..(leaf_idx + 1) * l];
            for k in 0..l {
                let r = src[k];
                if r != GAP_IDX && r != EXT_IDX {
                    dst[k] = r;
                }
            }
        }

        self.init_conserved_recursive(root);

        // Compute node distances and trace levels matching Tree.getTraceAnalysis.
        self.node_dists.clear();
        self.collect_node_distances(root, 0.0);
        self.node_dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        // Reset bitset trace state.
        self.traced.fill(0);
        self.first_level.fill(u32::MAX);

        // Seed traced with root conserved residues.
        {
            let rc = &self.conserved[root * l..(root + 1) * l];
            for (k, &val) in rc.iter().enumerate().take(l) {
                if val != u8::MAX {
                    self.traced[k >> 6] |= 1u64 << (k & 63);
                }
            }
        }

        let max_cover = query_cols.len() as f64 * max_coverage;
        let mut total_levels = 0u32;

        // Level 0: partition = direct internal children of root.
        self.partition.clear();
        let rl = self.left[root];
        let rr = self.right[root];
        if !self.is_leaf[rl] {
            self.partition.push(rl);
        }
        if !self.is_leaf[rr] {
            self.partition.push(rr);
        }

        if self.apply_trace_level(0, max_cover, query_cols) {
            total_levels = 1;
            let n_dists = self.node_dists.len();
            for di in 0..n_dists {
                let d = self.node_dists[di];
                self.partition.clear();
                self.collect_node_partition(root, d);
                if !self.apply_trace_level(total_levels, max_cover, query_cols) {
                    break;
                }
                total_levels += 1;
            }
        }

        if total_levels == 0 {
            out_depth.fill(0.0);
        } else {
            let inv = 1.0 / (total_levels as f64);
            for (j, &fl) in self.first_level.iter().enumerate() {
                out_depth[j] = if fl < total_levels {
                    (total_levels - fl) as f64 * inv
                } else {
                    0.0
                };
            }
        }
        true
    }

    /// Update `self.traced` with positions occurring in >= 2 backtraces of `self.partition`.
    /// Returns `false` if coverage exceeds `max_cover` (matching `ET.getRelativeTraceDepth`).
    fn apply_trace_level(&mut self, level: u32, max_cover: f64, query_cols: &[usize]) -> bool {
        let nw = self.n_words;
        self.seen_once.fill(0);
        self.seen_twice.fill(0);
        for &node in &self.partition {
            let bt = &self.backtrace[node * nw..(node + 1) * nw];
            for (w, &b) in bt.iter().enumerate().take(nw) {
                self.seen_twice[w] |= self.seen_once[w] & b;
                self.seen_once[w] |= b;
            }
        }
        // Check nongapped ref coverage before committing this level.
        let mut cov = 0usize;
        for w in 0..nw {
            cov += ((self.traced[w] | self.seen_twice[w]) & self.ref_mask[w]).count_ones() as usize;
        }
        if cov as f64 > max_cover {
            return false;
        }
        // Commit newly traced bits and record first_level for ungapped ref positions.
        for w in 0..nw {
            self.traced[w] |= self.seen_twice[w];
        }
        for (j, &col) in query_cols.iter().enumerate() {
            if self.first_level[j] == u32::MAX && (self.traced[col >> 6] & (1u64 << (col & 63))) != 0
            {
                self.first_level[j] = level;
            }
        }
        true
    }

    fn init_conserved_recursive(&mut self, node: usize) {
        if self.is_leaf[node] {
            return;
        }
        let l_child = self.left[node];
        let r_child = self.right[node];
        self.init_conserved_recursive(l_child);
        self.init_conserved_recursive(r_child);

        let aln_len = self.aln_len;
        let nw = self.n_words;
        let l_base = l_child * aln_len;
        let r_base = r_child * aln_len;
        let n_base = node * aln_len;
        let bt_l_base = l_child * nw;
        let bt_r_base = r_child * nw;
        // Process 64 positions per word so backtrace bits accumulate in registers.
        for w in 0..nw {
            let start = w << 6;
            let end = (start + 64).min(aln_len);
            let mut bt_l = 0u64;
            let mut bt_r = 0u64;
            for k in start..end {
                let lc = self.conserved[l_base + k];
                let rc = self.conserved[r_base + k];
                if lc == rc && lc != u8::MAX {
                    self.conserved[n_base + k] = lc;
                } else {
                    self.conserved[n_base + k] = u8::MAX;
                    let bit = 1u64 << (k - start);
                    if lc != u8::MAX {
                        bt_l |= bit;
                    }
                    if rc != u8::MAX {
                        bt_r |= bit;
                    }
                }
            }
            if bt_l != 0 {
                self.backtrace[bt_l_base + w] |= bt_l;
            }
            if bt_r != 0 {
                self.backtrace[bt_r_base + w] |= bt_r;
            }
        }
    }

    fn path_distance(&self, mut node: usize, path: &[u8]) -> f64 {
        let mut d = 0.0f64;
        for &dir in path {
            if dir == 0 {
                d += self.v_left[node];
                node = self.left[node];
            } else {
                d += self.v_right[node];
                node = self.right[node];
            }
        }
        d
    }

    fn shift_root(&mut self, root: usize, dir1: u8, dir2: u8) {
        let node = if dir1 == 0 { self.left[root] } else { self.right[root] };
        debug_assert!(!self.is_leaf[node]);
        let (next_node, next_dist) = if dir2 == 0 {
            (self.left[node], self.v_left[node])
        } else {
            (self.right[node], self.v_right[node])
        };
        let old_node = if dir1 == 0 { self.right[root] } else { self.left[root] };
        let old_dist = self.v_left[root] + self.v_right[root];

        if dir2 == 0 {
            self.left[node] = old_node;
            self.v_left[node] = old_dist;
            self.left[root] = next_node;
            self.v_left[root] = next_dist;
            self.right[root] = node;
            self.v_right[root] = 0.0;
        } else {
            self.right[node] = old_node;
            self.v_right[node] = old_dist;
            self.right[root] = next_node;
            self.v_right[root] = next_dist;
            self.left[root] = node;
            self.v_left[root] = 0.0;
        }
    }

    fn root_mid_tree(&mut self, root: usize, leaf1: usize, leaf2: usize) {
        self.p1.clear();
        self.p2.clear();
        if !find_path_arena(&self.left, &self.right, &self.is_leaf, root, leaf1, &mut self.p1)
            || !find_path_arena(&self.left, &self.right, &self.is_leaf, root, leaf2, &mut self.p2)
        {
            return;
        }
        let mut idx = 0usize;
        while self.p1.len().saturating_sub(idx) >= 2 && self.p2.len().saturating_sub(idx) >= 2 {
            if self.p1[idx] == self.p2[idx] {
                let d1 = self.p1[idx];
                let d2 = self.p1[idx + 1];
                let next_child = if d1 == 0 { self.left[root] } else { self.right[root] };
                if self.is_leaf[next_child] {
                    break;
                }
                self.shift_root(root, d1, d2);
                idx += 1;
                if self.p1[idx] != self.p2[idx] {
                    break;
                }
            } else {
                break;
            }
        }

        self.p1.clear();
        self.p2.clear();
        if !find_path_arena(&self.left, &self.right, &self.is_leaf, root, leaf1, &mut self.p1)
            || !find_path_arena(&self.left, &self.right, &self.is_leaf, root, leaf2, &mut self.p2)
        {
            return;
        }
        let dist1 = self.path_distance(root, &self.p1);
        let dist2 = self.path_distance(root, &self.p2);
        let mid = 0.5 * (dist1 + dist2);

        let (mut dist, target_leaf) = if dist2 > dist1 {
            (dist2 - mid, leaf2)
        } else {
            (dist1 - mid, leaf1)
        };
        self.p1.clear();
        find_path_arena(&self.left, &self.right, &self.is_leaf, root, target_leaf, &mut self.p1);
        let mut pos = 0usize;
        while self.p1.len().saturating_sub(pos) > 1 {
            let dir1 = self.p1[pos];
            let dir2 = self.p1[pos + 1];
            let edge = if dir1 == 0 { self.v_left[root] } else { self.v_right[root] };
            if dist < edge {
                if dir1 == 0 {
                    self.v_left[root] -= dist;
                    self.v_right[root] += dist;
                } else {
                    self.v_left[root] += dist;
                    self.v_right[root] -= dist;
                }
                break;
            } else {
                let next_child = if dir1 == 0 { self.left[root] } else { self.right[root] };
                if self.is_leaf[next_child] {
                    break;
                }
                self.shift_root(root, dir1, dir2);
                pos += 1;
                dist -= edge;
            }
        }
    }

    fn has_internal_child(&self, node: usize) -> bool {
        !self.is_leaf[self.left[node]] || !self.is_leaf[self.right[node]]
    }

    fn collect_node_distances(&mut self, node: usize, dist: f64) {
        let l = self.left[node];
        if !self.is_leaf[l] && self.has_internal_child(l) {
            let d = dist + self.v_left[node];
            self.node_dists.push(d);
            self.collect_node_distances(l, d);
        }
        let r = self.right[node];
        if !self.is_leaf[r] && self.has_internal_child(r) {
            let d = dist + self.v_right[node];
            self.node_dists.push(d);
            self.collect_node_distances(r, d);
        }
    }

    fn collect_node_partition(&mut self, node: usize, max_dist: f64) {
        let r = self.right[node];
        let diff_r = max_dist - self.v_right[node];
        if diff_r > 1e-7 {
            if !self.is_leaf[r] && self.has_internal_child(r) {
                self.collect_node_partition(r, diff_r);
            }
        } else if !self.is_leaf[r] {
            self.partition.push(r);
            if diff_r > -1e-7 {
                if !self.is_leaf[self.left[r]] {
                    self.partition.push(self.left[r]);
                }
                if !self.is_leaf[self.right[r]] {
                    self.partition.push(self.right[r]);
                }
                // Intentionally duplicated per JET2 so backtraces at exact cut enter trace immediately.
                self.partition.push(r);
            }
        }

        let l = self.left[node];
        let diff_l = max_dist - self.v_left[node];
        if diff_l > 1e-7 {
            if !self.is_leaf[l] && self.has_internal_child(l) {
                self.collect_node_partition(l, diff_l);
            }
        } else if !self.is_leaf[l] {
            self.partition.push(l);
            if diff_l > -1e-7 {
                if !self.is_leaf[self.left[l]] {
                    self.partition.push(self.left[l]);
                }
                if !self.is_leaf[self.right[l]] {
                    self.partition.push(self.right[l]);
                }
                self.partition.push(l);
            }
        }
    }
}

#[inline]
fn find_path_arena(
    left: &[usize],
    right: &[usize],
    is_leaf: &[bool],
    root: usize,
    target: usize,
    out: &mut Vec<u8>,
) -> bool {
    if root == target {
        return true;
    }
    if is_leaf[root] {
        return false;
    }
    out.push(0);
    if find_path_arena(left, right, is_leaf, left[root], target, out) {
        return true;
    }
    out.pop();
    out.push(1);
    if find_path_arena(left, right, is_leaf, right[root], target, out) {
        return true;
    }
    out.pop();
    false
}

#[inline]
fn pair_score_i32(si: &[u8], sj: &[u8], mat: &[i32; 24 * 24]) -> (f64, usize) {
    let mut score = 0i32;
    let mut aligned = 0usize;
    for (&a, &b) in si.iter().zip(sj.iter()) {
        if a < GAP_IDX && b < GAP_IDX {
            score += mat[(a as usize) * 24 + (b as usize)];
            aligned += 1;
        }
    }
    (score as f64, aligned)
}

#[inline]
fn pair_score_f64(si: &[u8], sj: &[u8], mat: &[f64; 24 * 24]) -> (f64, usize) {
    let mut score = 0.0f64;
    let mut aligned = 0usize;
    for (&a, &b) in si.iter().zip(sj.iter()) {
        if a < GAP_IDX && b < GAP_IDX {
            score += mat[(a as usize) * 24 + (b as usize)];
            aligned += 1;
        }
    }
    // HSDM scores are exact up to 1e-2; keep UNK_IDX sanity unused warning away.
    let _ = UNK_IDX;
    (score, aligned)
}
