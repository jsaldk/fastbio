//! Greedy acyclic consistency assembly via exact incremental transitive-closure
//! frontier matrices (`pred`/`succ` in compact `i16`), circular DSU equivalence classes,
//! delta-only member updates, bisection-order fragment merging, partial-fragment
//! BinaryHeap re-queuing, and deterministic ASAP topological column assignment.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::chain::PairFrag;
use crate::conf::{pair_log_f_q16, ProbTables, ScoreMatrix};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HeapFrag {
    total_weight_q16: i64,
    weight_q16: i32,
    len: u16,
    seq_i: u32,
    seq_j: u32,
    pos_i: u16,
    pos_j: u16,
}

impl Ord for HeapFrag {
    fn cmp(&self, other: &Self) -> Ordering {
        self.total_weight_q16
            .cmp(&other.total_weight_q16)
            .then_with(|| self.weight_q16.cmp(&other.weight_q16))
            .then_with(|| self.len.cmp(&other.len))
            .then_with(|| other.seq_i.cmp(&self.seq_i))
            .then_with(|| other.seq_j.cmp(&self.seq_j))
            .then_with(|| other.pos_i.cmp(&self.pos_i))
            .then_with(|| other.pos_j.cmp(&self.pos_j))
    }
}

impl PartialOrd for HeapFrag {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact incremental consistency graph maintaining strict transitive closure bounds:
/// - `pred[s][t][p]` = largest position `q` in sequence `t` such that `(t, q) < (s, p)` (or -1).
/// - `succ[s][t][p]` = smallest position `q` in sequence `t` such that `(s, p) < (t, q)` (or `L_t`).
///
/// Stored in `(s, t, p)` layout in compact `i16` (supporting sequences up to 32,760 residues,
/// halving L3 cache bandwidth vs `i32`).
struct ConsistencyGraph {
    n_seqs: usize,
    seq_lens: Vec<usize>,
    seq_offs: Vec<usize>,
    total_res: usize,
    res_seq: Vec<u32>,
    res_pos: Vec<u32>,

    parent: Vec<u32>,
    class_size: Vec<u32>,
    circ_next: Vec<u32>,

    st_off: Vec<usize>,
    pred: Vec<i16>,
    succ: Vec<i16>,

    old_eq_x: Vec<i16>,
    old_eq_y: Vec<i16>,
    members_x: Vec<(usize, usize)>,
    members_y: Vec<(usize, usize)>,
    old_pred_x: Vec<i16>,
    old_pred_y: Vec<i16>,
    old_succ_x: Vec<i16>,
    old_succ_y: Vec<i16>,
    new_pred: Vec<i16>,
    new_succ: Vec<i16>,
    new_min_ge: Vec<i16>,
    new_max_le: Vec<i16>,

    cx_pred_upd: Vec<usize>,
    cx_succ_upd: Vec<usize>,
    cy_pred_upd: Vec<usize>,
    cy_succ_upd: Vec<usize>,
    prop_succ_x: Vec<usize>,
    prop_succ_y: Vec<usize>,
    prop_pred_x: Vec<usize>,
    prop_pred_y: Vec<usize>,
    act_pred_s_x: Vec<usize>,
    act_pred_s_y: Vec<usize>,
    act_succ_s_x: Vec<usize>,
    act_succ_s_y: Vec<usize>,
}

impl ConsistencyGraph {
    fn new(seq_lens: &[usize]) -> Self {
        let n_seqs = seq_lens.len();
        let mut seq_offs = Vec::with_capacity(n_seqs + 1);
        let mut acc = 0usize;
        for &l in seq_lens {
            seq_offs.push(acc);
            acc += l;
        }
        seq_offs.push(acc);
        let total_res = acc;

        let mut res_seq = Vec::with_capacity(total_res);
        let mut res_pos = Vec::with_capacity(total_res);
        for (s, &l) in seq_lens.iter().enumerate() {
            for p in 0..l {
                res_seq.push(s as u32);
                res_pos.push(p as u32);
            }
        }

        let parent: Vec<u32> = (0..total_res as u32).collect();
        let class_size = vec![1u32; total_res];
        let circ_next: Vec<u32> = (0..total_res as u32).collect();

        let mut st_off = vec![0usize; n_seqs * n_seqs];
        let mut flat_pos = 0usize;
        for s in 0..n_seqs {
            let ls = seq_lens[s];
            for t in 0..n_seqs {
                st_off[s * n_seqs + t] = flat_pos;
                flat_pos += ls;
            }
        }
        let mut pred = vec![-1i16; flat_pos];
        let mut succ = vec![0i16; flat_pos];
        for s in 0..n_seqs {
            let ls = seq_lens[s];
            for t in 0..n_seqs {
                let off = st_off[s * n_seqs + t];
                if s == t {
                    for p in 0..ls {
                        pred[off + p] = (p as i16) - 1;
                        succ[off + p] = (p as i16) + 1;
                    }
                } else {
                    let lt = seq_lens[t] as i16;
                    succ[off..off + ls].fill(lt);
                }
            }
        }

        Self {
            n_seqs,
            seq_lens: seq_lens.to_vec(),
            seq_offs,
            total_res,
            res_seq,
            res_pos,
            parent,
            class_size,
            circ_next,
            st_off,
            pred,
            succ,
            old_eq_x: vec![-1; n_seqs],
            old_eq_y: vec![-1; n_seqs],
            members_x: Vec::with_capacity(n_seqs),
            members_y: Vec::with_capacity(n_seqs),
            old_pred_x: vec![-1; n_seqs],
            old_pred_y: vec![-1; n_seqs],
            old_succ_x: vec![0; n_seqs],
            old_succ_y: vec![0; n_seqs],
            new_pred: vec![-1; n_seqs],
            new_succ: vec![0; n_seqs],
            new_min_ge: vec![0; n_seqs],
            new_max_le: vec![-1; n_seqs],
            cx_pred_upd: Vec::with_capacity(n_seqs),
            cx_succ_upd: Vec::with_capacity(n_seqs),
            cy_pred_upd: Vec::with_capacity(n_seqs),
            cy_succ_upd: Vec::with_capacity(n_seqs),
            prop_succ_x: Vec::with_capacity(n_seqs),
            prop_succ_y: Vec::with_capacity(n_seqs),
            prop_pred_x: Vec::with_capacity(n_seqs),
            prop_pred_y: Vec::with_capacity(n_seqs),
            act_pred_s_x: Vec::with_capacity(n_seqs),
            act_pred_s_y: Vec::with_capacity(n_seqs),
            act_succ_s_x: Vec::with_capacity(n_seqs),
            act_succ_s_y: Vec::with_capacity(n_seqs),
        }
    }

    #[inline]
    fn idx(&self, s: usize, p: usize) -> usize {
        self.seq_offs[s] + p
    }

    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    #[inline]
    fn check_pair(&mut self, i: usize, a: usize, j: usize, b: usize) -> u8 {
        let x = self.idx(i, a) as u32;
        let y = self.idx(j, b) as u32;
        if self.find(x) == self.find(y) {
            return 1;
        }
        let succ_x_j = self.succ[self.st_off[i * self.n_seqs + j] + a];
        let succ_y_i = self.succ[self.st_off[j * self.n_seqs + i] + b];
        if succ_x_j > (b as i16) && succ_y_i > (a as i16) {
            2
        } else {
            0
        }
    }

    /// Merge equivalence classes of `(i, a)` and `(j, b)` using delta-only updates.
    fn merge_pair(&mut self, i: usize, a: usize, j: usize, b: usize) {
        let x = self.idx(i, a) as u32;
        let y = self.idx(j, b) as u32;
        let rx = self.find(x);
        let ry = self.find(y);
        if rx == ry {
            return;
        }

        let n = self.n_seqs;
        self.members_x.clear();
        self.members_y.clear();

        let mut cur = x;
        loop {
            let s = self.res_seq[cur as usize] as usize;
            let p = self.res_pos[cur as usize] as usize;
            self.old_eq_x[s] = p as i16;
            self.members_x.push((s, p));
            cur = self.circ_next[cur as usize];
            if cur == x {
                break;
            }
        }
        cur = y;
        loop {
            let s = self.res_seq[cur as usize] as usize;
            let p = self.res_pos[cur as usize] as usize;
            self.old_eq_y[s] = p as i16;
            self.members_y.push((s, p));
            cur = self.circ_next[cur as usize];
            if cur == y {
                break;
            }
        }

        self.cx_pred_upd.clear();
        self.cx_succ_upd.clear();
        self.cy_pred_upd.clear();
        self.cy_succ_upd.clear();
        self.prop_succ_x.clear();
        self.prop_succ_y.clear();
        self.prop_pred_x.clear();
        self.prop_pred_y.clear();
        self.act_pred_s_x.clear();
        self.act_pred_s_y.clear();
        self.act_succ_s_x.clear();
        self.act_succ_s_y.clear();

        let row_i = i * n;
        let row_j = j * n;
        for t in 0..n {
            let px = self.pred[self.st_off[row_i + t] + a];
            let sx = self.succ[self.st_off[row_i + t] + a];
            let py = self.pred[self.st_off[row_j + t] + b];
            let sy = self.succ[self.st_off[row_j + t] + b];
            self.old_pred_x[t] = px;
            self.old_succ_x[t] = sx;
            self.old_pred_y[t] = py;
            self.old_succ_y[t] = sy;

            if px > py {
                self.act_pred_s_x.push(t);
            } else if py > px {
                self.act_pred_s_y.push(t);
            }
            if sx < sy {
                self.act_succ_s_x.push(t);
            } else if sy < sx {
                self.act_succ_s_y.push(t);
            }

            let eqx = self.old_eq_x[t];
            let eqy = self.old_eq_y[t];
            let eq = if eqx >= 0 { eqx } else { eqy };
            let np = if px > py { px } else { py };
            let ns = if sx < sy { sx } else { sy };

            self.new_pred[t] = np;
            self.new_succ[t] = ns;

            if np > px {
                self.cx_pred_upd.push(t);
            }
            if ns < sx {
                self.cx_succ_upd.push(t);
            }
            if np > py {
                self.cy_pred_upd.push(t);
            }
            if ns < sy {
                self.cy_succ_upd.push(t);
            }

            let old_min_ge_x = if eqx >= 0 { eqx } else { sx };
            let old_min_ge_y = if eqy >= 0 { eqy } else { sy };
            let new_min_ge = if eq >= 0 { eq } else { ns };

            let old_max_le_x = if eqx >= 0 { eqx } else { px };
            let old_max_le_y = if eqy >= 0 { eqy } else { py };
            let new_max_le = if eq >= 0 { eq } else { np };

            self.new_min_ge[t] = new_min_ge;
            self.new_max_le[t] = new_max_le;

            if new_min_ge < old_min_ge_x {
                self.prop_succ_x.push(t);
            }
            if new_min_ge < old_min_ge_y {
                self.prop_succ_y.push(t);
            }
            if new_max_le > old_max_le_x {
                self.prop_pred_x.push(t);
            }
            if new_max_le > old_max_le_y {
                self.prop_pred_y.push(t);
            }
        }

        for &(s, _) in &self.members_x {
            self.old_eq_x[s] = -1;
        }
        for &(s, _) in &self.members_y {
            self.old_eq_y[s] = -1;
        }

        if self.class_size[rx as usize] >= self.class_size[ry as usize] {
            self.parent[ry as usize] = rx;
            self.class_size[rx as usize] += self.class_size[ry as usize];
        } else {
            self.parent[rx as usize] = ry;
            self.class_size[ry as usize] += self.class_size[rx as usize];
        }
        let nx = self.circ_next[x as usize];
        let ny = self.circ_next[y as usize];
        self.circ_next[x as usize] = ny;
        self.circ_next[y as usize] = nx;

        // 1. Delta-only update of members in C_x and C_y
        if !self.cx_pred_upd.is_empty() {
            for &(ws, wp) in &self.members_x {
                let rb = ws * n;
                for &t in &self.cx_pred_upd {
                    self.pred[self.st_off[rb + t] + wp] = self.new_pred[t];
                }
            }
        }
        if !self.cx_succ_upd.is_empty() {
            for &(ws, wp) in &self.members_x {
                let rb = ws * n;
                for &t in &self.cx_succ_upd {
                    self.succ[self.st_off[rb + t] + wp] = self.new_succ[t];
                }
            }
        }
        if !self.cy_pred_upd.is_empty() {
            for &(ws, wp) in &self.members_y {
                let rb = ws * n;
                for &t in &self.cy_pred_upd {
                    self.pred[self.st_off[rb + t] + wp] = self.new_pred[t];
                }
            }
        }
        if !self.cy_succ_upd.is_empty() {
            for &(ws, wp) in &self.members_y {
                let rb = ws * n;
                for &t in &self.cy_succ_upd {
                    self.succ[self.st_off[rb + t] + wp] = self.new_succ[t];
                }
            }
        }

        // 2. Propagate tighter `succ` ONLY to p in (old_pred_y[s] ..= old_pred_x[s]]
        if !self.prop_succ_x.is_empty() && !self.act_pred_s_x.is_empty() {
            for &s in &self.act_pred_s_x {
                let p_hi = self.old_pred_x[s] as usize;
                let p_lo = (self.old_pred_y[s] + 1).max(0) as usize;
                let rb = s * n;
                for &t in &self.prop_succ_x {
                    let lim = self.new_min_ge[t];
                    let off = self.st_off[rb + t];
                    let slice = &mut self.succ[off + p_lo..=off + p_hi];
                    for slot in slice.iter_mut().rev() {
                        if *slot <= lim {
                            break;
                        }
                        *slot = lim;
                    }
                }
            }
        }

        // 3. Propagate tighter `succ` ONLY to p in (old_pred_x[s] ..= old_pred_y[s]]
        if !self.prop_succ_y.is_empty() && !self.act_pred_s_y.is_empty() {
            for &s in &self.act_pred_s_y {
                let p_hi = self.old_pred_y[s] as usize;
                let p_lo = (self.old_pred_x[s] + 1).max(0) as usize;
                let rb = s * n;
                for &t in &self.prop_succ_y {
                    let lim = self.new_min_ge[t];
                    let off = self.st_off[rb + t];
                    let slice = &mut self.succ[off + p_lo..=off + p_hi];
                    for slot in slice.iter_mut().rev() {
                        if *slot <= lim {
                            break;
                        }
                        *slot = lim;
                    }
                }
            }
        }

        // 4. Propagate tighter `pred` ONLY to p in [old_succ_x[s] .. old_succ_y[s])
        if !self.prop_pred_x.is_empty() && !self.act_succ_s_x.is_empty() {
            for &s in &self.act_succ_s_x {
                let p_lo = self.old_succ_x[s] as usize;
                let p_hi = (self.old_succ_y[s] as usize).min(self.seq_lens[s]);
                let rb = s * n;
                for &t in &self.prop_pred_x {
                    let lim = self.new_max_le[t];
                    let off = self.st_off[rb + t];
                    let slice = &mut self.pred[off + p_lo..off + p_hi];
                    for slot in slice.iter_mut() {
                        if *slot >= lim {
                            break;
                        }
                        *slot = lim;
                    }
                }
            }
        }

        // 5. Propagate tighter `pred` ONLY to p in [old_succ_y[s] .. old_succ_x[s])
        if !self.prop_pred_y.is_empty() && !self.act_succ_s_y.is_empty() {
            for &s in &self.act_succ_s_y {
                let p_lo = self.old_succ_y[s] as usize;
                let p_hi = (self.old_succ_x[s] as usize).min(self.seq_lens[s]);
                let rb = s * n;
                for &t in &self.prop_pred_y {
                    let lim = self.new_max_le[t];
                    let off = self.st_off[rb + t];
                    let slice = &mut self.pred[off + p_lo..off + p_hi];
                    for slot in slice.iter_mut() {
                        if *slot >= lim {
                            break;
                        }
                        *slot = lim;
                    }
                }
            }
        }
    }

    /// Merge a sorted list of consistent positions `ks[0..m]` in endpoint-first + bisection order.
    /// Mathematically identical to linear order (adding equalities to a partial order is commutative)
    /// while eliminating the O(len * L) repeated tail scans of linear left-to-right merging.
    fn merge_fragment_bisect(&mut self, i: usize, a: usize, j: usize, b: usize, ks: &[usize]) {
        let m = ks.len();
        if m == 0 {
            return;
        }
        let k0 = ks[0];
        if self.check_pair(i, a + k0, j, b + k0) == 2 {
            self.merge_pair(i, a + k0, j, b + k0);
        }
        if m == 1 {
            return;
        }
        let kl = ks[m - 1];
        if self.check_pair(i, a + kl, j, b + kl) == 2 {
            self.merge_pair(i, a + kl, j, b + kl);
        }
        if m == 2 {
            return;
        }
        // Iterative BFS bisection over interior indices [1..m-1)
        let mut stack: [(usize, usize); 64] = [(0, 0); 64];
        let mut sp = 0usize;
        stack[sp] = (1, m - 1);
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let (lo, hi) = stack[sp];
            if lo >= hi {
                continue;
            }
            let mid = (lo + hi) >> 1;
            let km = ks[mid];
            if self.check_pair(i, a + km, j, b + km) == 2 {
                self.merge_pair(i, a + km, j, b + km);
            }
            if mid + 1 < hi && sp < stack.len() {
                stack[sp] = (mid + 1, hi);
                sp += 1;
            }
            if lo < mid && sp < stack.len() {
                stack[sp] = (lo, mid);
                sp += 1;
            }
        }
    }
}

/// Assemble a consistent multiple sequence alignment from weighted fragments.
#[allow(clippy::too_many_arguments)]
pub fn assemble_msa(
    raw_seqs: &[Vec<u8>],
    encoded_seqs: &[Vec<u8>],
    frags: &[PairFrag],
    smat: &ScoreMatrix,
    probs: &ProbTables,
    min_frag_len: usize,
    r_thresh_q16: i32,
    suppress_unaligned_cols: bool,
) -> Result<Vec<Vec<u8>>, String> {
    let n_seqs = raw_seqs.len();
    if n_seqs == 0 {
        return Ok(Vec::new());
    }
    if n_seqs == 1 {
        let lower: Vec<u8> = raw_seqs[0].iter().map(|b| b.to_ascii_lowercase()).collect();
        return Ok(vec![lower]);
    }

    let seq_lens: Vec<usize> = raw_seqs.iter().map(|s| s.len()).collect();
    let max_len = seq_lens.iter().copied().max().unwrap_or(0);
    if max_len > 32_700 {
        return Err(format!(
            "sequence length {max_len} exceeds 16-bit consistency bound limit (32700)"
        ));
    }

    let mut graph = ConsistencyGraph::new(&seq_lens);

    let mut heap: BinaryHeap<HeapFrag> = BinaryHeap::with_capacity(frags.len());
    for f in frags {
        if f.len >= min_frag_len as u16 && f.weight_q16 > r_thresh_q16 {
            heap.push(HeapFrag {
                total_weight_q16: f.total_weight_q16,
                weight_q16: f.weight_q16,
                len: f.len,
                seq_i: f.seq_i,
                seq_j: f.seq_j,
                pos_i: f.pos_i,
                pos_j: f.pos_j,
            });
        }
    }

    let mut pair_log_f = vec![0i32; n_seqs * n_seqs];
    for i in 0..n_seqs {
        for j in 0..n_seqs {
            pair_log_f[i * n_seqs + j] = pair_log_f_q16(seq_lens[i], seq_lens[j]);
        }
    }

    let is_dna_id = smat.is_dna_identity;
    let mat = &smat.mat_32x32;
    let max_frag = probs.max_frag_len;
    let mut status_buf: Vec<u8> = Vec::with_capacity(128);
    let mut new_ks: Vec<usize> = Vec::with_capacity(128);

    while let Some(f) = heap.pop() {
        let i = f.seq_i as usize;
        let j = f.seq_j as usize;
        let a = f.pos_i as usize;
        let b = f.pos_j as usize;
        let len = f.len as usize;

        let off_i = graph.seq_offs[i] + a;
        let off_j = graph.seq_offs[j] + b;
        let mut all_already = true;
        for k in 0..len {
            if graph.find((off_i + k) as u32) != graph.find((off_j + k) as u32) {
                all_already = false;
                break;
            }
        }
        if all_already {
            continue;
        }

        status_buf.clear();
        new_ks.clear();
        let mut all_ok = true;
        for k in 0..len {
            let st = graph.check_pair(i, a + k, j, b + k);
            status_buf.push(st);
            if st == 0 {
                all_ok = false;
            } else if st == 2 {
                new_ks.push(k);
            }
        }
        if new_ks.is_empty() {
            continue;
        }
        if all_ok {
            graph.merge_fragment_bisect(i, a, j, b, &new_ks);
        } else {
            let seq_a = &encoded_seqs[i];
            let seq_b = &encoded_seqs[j];
            let log_f = pair_log_f[i * n_seqs + j];

            let mut k = 0usize;
            while k < len {
                while k < len && status_buf[k] == 0 {
                    k += 1;
                }
                let st_k = k;
                let mut sub_has_new = false;
                while k < len && status_buf[k] != 0 {
                    if status_buf[k] == 2 {
                        sub_has_new = true;
                    }
                    k += 1;
                }
                let sub_len = k - st_k;
                if sub_has_new && sub_len >= min_frag_len {
                    let mut trim_l = st_k;
                    let mut trim_r = k;
                    while trim_l < trim_r {
                        let ca = seq_a[a + trim_l] as usize;
                        let cb = seq_b[b + trim_l] as usize;
                        let sc = if is_dna_id {
                            if ca == cb && ca < 4 { 1 } else { 0 }
                        } else {
                            mat[(ca << 5) | cb]
                        };
                        if sc > 0 {
                            break;
                        }
                        trim_l += 1;
                    }
                    while trim_r > trim_l {
                        let ca = seq_a[a + trim_r - 1] as usize;
                        let cb = seq_b[b + trim_r - 1] as usize;
                        let sc = if is_dna_id {
                            if ca == cb && ca < 4 { 1 } else { 0 }
                        } else {
                            mat[(ca << 5) | cb]
                        };
                        if sc > 0 {
                            break;
                        }
                        trim_r -= 1;
                    }
                    let tlen = trim_r - trim_l;
                    if tlen >= min_frag_len {
                        let mut raw_sc = 0i32;
                        for p in trim_l..trim_r {
                            let ca = seq_a[a + p] as usize;
                            let cb = seq_b[b + p] as usize;
                            raw_sc += if is_dna_id {
                                if ca == cb && ca < 4 { 1 } else { 0 }
                            } else {
                                mat[(ca << 5) | cb] as i32
                            };
                        }
                        let new_w = probs.weight_q16(tlen.min(max_frag), raw_sc, log_f);
                        if new_w > r_thresh_q16 {
                            let scaled_total = if f.weight_q16 > 0 {
                                ((f.total_weight_q16 as i128) * (new_w as i128)
                                    / (f.weight_q16 as i128)) as i64
                            } else {
                                new_w as i64
                            };
                            heap.push(HeapFrag {
                                total_weight_q16: scaled_total.max(new_w as i64),
                                weight_q16: new_w,
                                len: tlen as u16,
                                seq_i: f.seq_i,
                                seq_j: f.seq_j,
                                pos_i: (a + trim_l) as u16,
                                pos_j: (b + trim_l) as u16,
                            });
                        }
                    }
                }
            }
        }
    }

    // Build quotient DAG over DSU equivalence classes and run ASAP topological column assignment
    let total_res = graph.total_res;
    let mut root_to_node = vec![u32::MAX; total_res];
    let mut node_size: Vec<u32> = Vec::new();
    let mut node_key: Vec<(u32, u32)> = Vec::new();

    let mut res_node = vec![0u32; total_res];
    for (r_idx, slot) in res_node.iter_mut().enumerate() {
        let root = graph.find(r_idx as u32) as usize;
        let nid = if root_to_node[root] == u32::MAX {
            let id = node_size.len() as u32;
            root_to_node[root] = id;
            node_size.push(graph.class_size[root]);
            node_key.push((graph.res_seq[r_idx], graph.res_pos[r_idx]));
            id
        } else {
            let id = root_to_node[root];
            let k = (graph.res_seq[r_idx], graph.res_pos[r_idx]);
            if k < node_key[id as usize] {
                node_key[id as usize] = k;
            }
            id
        };
        *slot = nid;
    }

    let n_nodes = node_size.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_nodes];
    let mut indeg = vec![0u32; n_nodes];
    for (s, &ls) in seq_lens.iter().enumerate() {
        let off = graph.seq_offs[s];
        for p in 0..ls.saturating_sub(1) {
            let u = res_node[off + p] as usize;
            let v = res_node[off + p + 1];
            adj[u].push(v);
            indeg[v as usize] += 1;
        }
    }

    #[derive(Copy, Clone, Eq, PartialEq)]
    struct ReadyNode((u32, u32), u32);
    impl Ord for ReadyNode {
        fn cmp(&self, other: &Self) -> Ordering {
            other.0.cmp(&self.0).then_with(|| other.1.cmp(&self.1))
        }
    }
    impl PartialOrd for ReadyNode {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut ready = BinaryHeap::new();
    for nid in 0..n_nodes {
        if indeg[nid] == 0 {
            ready.push(ReadyNode(node_key[nid], nid as u32));
        }
    }

    let mut col = vec![0usize; n_nodes];
    let mut visited = 0usize;
    let mut max_col = 0usize;
    let mut col_has_core: Vec<bool> = Vec::new();

    while let Some(ReadyNode(_, u32_u)) = ready.pop() {
        let u = u32_u as usize;
        visited += 1;
        let mut c = col[u];
        if node_size[u] >= 2 {
            while c < col_has_core.len() && col_has_core[c] {
                c += 1;
            }
            if c >= col_has_core.len() {
                col_has_core.resize(c + 1, false);
            }
            col_has_core[c] = true;
            col[u] = c;
        }
        if c > max_col {
            max_col = c;
        }
        for &v32 in &adj[u] {
            let v = v32 as usize;
            if c + 1 > col[v] {
                col[v] = c + 1;
            }
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.push(ReadyNode(node_key[v], v32));
            }
        }
    }

    if visited != n_nodes {
        return Err(format!(
            "internal consistency error: alignment graph cycle detected ({visited}/{n_nodes} nodes)"
        ));
    }

    let aln_len = if total_res == 0 { 0 } else { max_col + 1 };
    let mut rows = vec![vec![b'-'; aln_len]; n_seqs];
    for s in 0..n_seqs {
        let off = graph.seq_offs[s];
        let raw = &raw_seqs[s];
        for (p, &ch) in raw.iter().enumerate() {
            let nid = res_node[off + p] as usize;
            let c = col[nid];
            let aligned = node_size[nid] >= 2;
            rows[s][c] = if aligned {
                ch.to_ascii_uppercase()
            } else {
                ch.to_ascii_lowercase()
            };
        }
    }

    if suppress_unaligned_cols && aln_len > 0 {
        let mut keep = vec![false; aln_len];
        for c in 0..aln_len {
            if rows.iter().any(|r| r[c].is_ascii_uppercase()) {
                keep[c] = true;
            }
        }
        for row in &mut rows {
            let mut filtered = Vec::with_capacity(aln_len);
            for (c, &ch) in row.iter().enumerate() {
                if keep[c] {
                    filtered.push(ch);
                }
            }
            *row = filtered;
        }
    }

    Ok(rows)
}
