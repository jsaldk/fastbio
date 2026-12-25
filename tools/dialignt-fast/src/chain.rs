//! Exact O(F log L) 2D pairwise optimal fragment chaining via Fenwick tree (BIT).
//! Deterministic canonical ordering guarantees bit-exact chains across CPU & GPU.

use crate::simd::RawFrag;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairFrag {
    pub seq_i: u32,
    pub seq_j: u32,
    pub pos_i: u16,
    pub pos_j: u16,
    pub len: u16,
    pub raw_score: u16,
    pub weight_q16: i32,
    pub total_weight_q16: i64,
}

pub struct ChainWorkspace {
    sorted: Vec<RawFrag>,
    // Packed event: (x_coord << 33) | (kind << 32) | frag_idx, where kind 0=insert, 1=query.
    events: Vec<u64>,
    bit_val: Vec<i64>,
    bit_idx: Vec<i32>,
    dp: Vec<i64>,
    prev: Vec<i32>,
}

impl ChainWorkspace {
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            sorted: Vec::with_capacity(512),
            events: Vec::with_capacity(1024),
            bit_val: vec![0i64; max_seq_len + 4],
            bit_idx: vec![-1i32; max_seq_len + 4],
            dp: Vec::with_capacity(512),
            prev: Vec::with_capacity(512),
        }
    }

    /// Given raw candidate fragments for `(seq_i, seq_j)`, computes the exact
    /// maximum-weight strictly non-overlapping chain `a1 + l1 <= a2 && b1 + l1 <= b2`.
    pub fn chain_pair(
        &mut self,
        seq_i: u32,
        seq_j: u32,
        lb: usize,
        raw: &[RawFrag],
        out: &mut Vec<PairFrag>,
    ) {
        if raw.is_empty() {
            return;
        }
        self.sorted.clear();
        self.sorted.extend_from_slice(raw);
        // Canonical deterministic order regardless of diagonal/thread arrival order
        self.sorted.sort_unstable_by(|a, b| {
            a.pos_a
                .cmp(&b.pos_a)
                .then_with(|| a.pos_b.cmp(&b.pos_b))
                .then_with(|| a.len.cmp(&b.len))
                .then_with(|| b.weight_q16.cmp(&a.weight_q16))
        });

        let f_len = self.sorted.len();
        self.events.clear();
        self.events.reserve(f_len * 2);
        for (idx, f) in self.sorted.iter().enumerate() {
            let a0 = f.pos_a as u64;
            let a1 = a0 + f.len as u64;
            let u = idx as u64;
            // kind=0 (insert at a_end) sorts BEFORE kind=1 (query at a_start) at equal x
            self.events.push((a1 << 33) | u);
            self.events.push((a0 << 33) | (1u64 << 32) | u);
        }
        self.events.sort_unstable();

        let bit_n = lb + 2;
        if self.bit_val.len() < bit_n + 1 {
            self.bit_val.resize(bit_n + 1, 0);
            self.bit_idx.resize(bit_n + 1, -1);
        } else {
            self.bit_val[..=bit_n].fill(0);
            self.bit_idx[..=bit_n].fill(-1);
        }

        self.dp.clear();
        self.dp.resize(f_len, 0);
        self.prev.clear();
        self.prev.resize(f_len, -1);

        let mut best_total = 0i64;
        let mut best_last = -1i32;

        for &ev in &self.events {
            let kind = (ev >> 32) & 1;
            let idx = (ev & 0xffff_ffff) as usize;
            let f = self.sorted[idx];
            if kind == 1 {
                // Query max dp over b_end <= f.pos_b (1-based index: pos_b + 1)
                let mut q = (f.pos_b as usize) + 1;
                if q > bit_n {
                    q = bit_n;
                }
                let mut best_v = 0i64;
                let mut best_p = -1i32;
                while q > 0 {
                    let v = self.bit_val[q];
                    let p = self.bit_idx[q];
                    if v > best_v || (v == best_v && p >= 0 && (best_p < 0 || p < best_p)) {
                        best_v = v;
                        best_p = p;
                    }
                    q &= q - 1;
                }
                let val = best_v + (f.weight_q16 as i64);
                self.dp[idx] = val;
                self.prev[idx] = best_p;
                if val > best_total
                    || (val == best_total && (best_last < 0 || (idx as i32) < best_last))
                {
                    best_total = val;
                    best_last = idx as i32;
                }
            } else {
                // Insert dp[idx] at b_end = f.pos_b + f.len (1-based index: b_end + 1)
                let mut pos = (f.pos_b as usize) + (f.len as usize) + 1;
                let val = self.dp[idx];
                let pidx = idx as i32;
                while pos <= bit_n {
                    let cur_v = self.bit_val[pos];
                    let cur_p = self.bit_idx[pos];
                    if val > cur_v || (val == cur_v && (cur_p < 0 || pidx < cur_p)) {
                        self.bit_val[pos] = val;
                        self.bit_idx[pos] = pidx;
                    }
                    pos += pos & pos.wrapping_neg();
                }
            }
        }

        // Backtrack optimal chain in forward order
        let start_out = out.len();
        let mut cur = best_last;
        while cur >= 0 {
            let f = self.sorted[cur as usize];
            out.push(PairFrag {
                seq_i,
                seq_j,
                pos_i: f.pos_a,
                pos_j: f.pos_b,
                len: f.len,
                raw_score: f.raw_score,
                weight_q16: f.weight_q16,
                total_weight_q16: f.weight_q16 as i64,
            });
            cur = self.prev[cur as usize];
        }
        out[start_out..].reverse();
    }
}
