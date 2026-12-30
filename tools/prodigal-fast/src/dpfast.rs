//! Fast, result-identical gene-calling DP.
//!
//! Upstream updates node i from each predecessor j in increasing order with
//! `if (v_j >= score_i) take j`, starting from score_i = 0. The final state is
//! therefore the maximum v_j (if >= 0) attained at the *largest* j - an
//! order-independent argmax. This lets us:
//!   * visit only predecessor kinds that can form a valid connection
//!     (per-kind candidate lists instead of every node in the window);
//!   * evaluate the dominant intergenic connections (3'fwd->5'fwd,
//!     5'rev->5'fwd, 5'rev->3'rev and far 3'fwd->3'rev) from compact
//!     struct-of-arrays with a precomputed distance table, using the very
//!     same floating-point expressions as upstream;
//!   * fall back to the literal connection logic for all remaining cases.
//! `dprog_ref` (the literal port) is kept and cross-checked in tests.

use crate::dprog::{dprog_finish, window_start, MAX_OPP_OVLP};
use crate::node::*;
use crate::sequence::STOP;
use crate::training::Training;

const FS: u8 = 0; // 5' fwd (start, strand 1)
const FT: u8 = 1; // 3' fwd (stop, strand 1)
const RS: u8 = 2; // 5' rev (start, strand -1)
const RT: u8 = 3; // 3' rev (stop, strand -1)

#[inline(always)]
fn kind_of(n: &Node) -> u8 {
    match (n.strand == 1, n.ntype == STOP) {
        (true, false) => FS,
        (true, true) => FT,
        (false, false) => RS,
        (false, true) => RT,
    }
}

#[inline(always)]
fn bias_score(t: &Training, n: &Node) -> f64 {
    t.bias[0] * n.gc_score[0] + t.bias[1] * n.gc_score[1] + t.bias[2] * n.gc_score[2]
}

/// Literal score_connection logic without mutation: returns the candidate
/// value n1.score + score and maxfr, or None for an invalid connection.
#[inline]
pub fn conn(nod: &[Node], p1: usize, p2: usize, tinf: &Training, flag: i32) -> Option<(f64, i32)> {
    let n1 = &nod[p1];
    let n2 = &nod[p2];
    let mut left = n1.ndx;
    let mut right = n2.ndx;
    let mut ovlp: i32 = 0;
    let mut maxfr: i32 = -1;
    let mut score = 0.0f64;
    let mut scr_mod = 0.0f64;
    let st = tinf.st_wt;

    if n1.ntype != STOP && n2.ntype != STOP && n1.strand == n2.strand {
        return None;
    } else if n1.strand == 1 && n1.ntype != STOP && n2.strand == -1 {
        return None;
    } else if n1.strand == -1 && n1.ntype == STOP && n2.strand == 1 {
        return None;
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == 1 && n2.ntype == STOP {
        return None;
    }
    if n1.traceb == -1 && n1.strand == 1 && n1.ntype == STOP {
        return None;
    }
    if n1.traceb == -1 && n1.strand == -1 && n1.ntype != STOP {
        return None;
    } else if n1.strand == n2.strand && n1.strand == 1 && n1.ntype != STOP && n2.ntype == STOP {
        if n2.stop_val >= n1.ndx {
            return None;
        }
        if n1.ndx % 3 != n2.ndx % 3 {
            return None;
        }
        right += 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, n1);
        } else if flag == 1 {
            score = n1.cscore + n1.sscore;
        }
    } else if n1.strand == n2.strand && n1.strand == -1 && n1.ntype == STOP && n2.ntype != STOP {
        if n1.stop_val <= n2.ndx {
            return None;
        }
        if n1.ndx % 3 != n2.ndx % 3 {
            return None;
        }
        left -= 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, n2);
        } else if flag == 1 {
            score = n2.cscore + n2.sscore;
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == 1 && n2.ntype != STOP {
        left += 2;
        if left >= right {
            return None;
        }
        if flag == 1 {
            score = intergenic_mod(n1, n2, st);
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype == STOP {
        left += 2;
        right -= 2;
        if left >= right {
            return None;
        }
        maxfr = -1;
        let mut maxval = 0.0f64;
        for i in 0..3 {
            if n2.star_ptr[i] == -1 {
                continue;
            }
            let n3 = &nod[n2.star_ptr[i] as usize];
            ovlp = left - n3.stop_val + 3;
            if ovlp <= 0 || ovlp >= MAX_OPP_OVLP {
                continue;
            }
            if ovlp >= n3.ndx - left {
                continue;
            }
            if n1.traceb == -1 {
                continue;
            }
            if ovlp >= n3.stop_val - nod[n1.traceb as usize].ndx - 2 {
                continue;
            }
            if (flag == 1 && n3.cscore + n3.sscore + intergenic_mod(n3, n2, st) > maxval)
                || (flag == 0 && bias_score(tinf, n3) > maxval)
            {
                maxfr = i as i32;
                maxval = n3.cscore + n3.sscore + intergenic_mod(n3, n2, st);
            }
        }
        if maxfr != -1 {
            let n3 = &nod[n2.star_ptr[maxfr as usize] as usize];
            if flag == 0 {
                scr_mod = bias_score(tinf, n3);
            } else if flag == 1 {
                score = n3.cscore + n3.sscore + intergenic_mod(n3, n2, st);
            }
        } else if flag == 1 {
            score = intergenic_mod(n1, n2, st);
        }
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == -1 && n2.ntype == STOP {
        right -= 2;
        if left >= right {
            return None;
        }
        if flag == 1 {
            score = intergenic_mod(n1, n2, st);
        }
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == 1 && n2.ntype != STOP {
        if left >= right {
            return None;
        }
        if flag == 1 {
            score = intergenic_mod(n1, n2, st);
        }
    } else if n1.strand == 1 && n2.strand == 1 && n1.ntype == STOP && n2.ntype == STOP {
        if n2.stop_val >= n1.ndx {
            return None;
        }
        if n1.star_ptr[(n2.ndx % 3) as usize] == -1 {
            return None;
        }
        let n3 = &nod[n1.star_ptr[(n2.ndx % 3) as usize] as usize];
        left = n3.ndx;
        right += 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, n3);
        } else if flag == 1 {
            score = n3.cscore + n3.sscore + intergenic_mod(n1, n3, st);
        }
    } else if n1.strand == -1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype == STOP {
        if n1.stop_val <= n2.ndx {
            return None;
        }
        if n2.star_ptr[(n1.ndx % 3) as usize] == -1 {
            return None;
        }
        let n3 = &nod[n2.star_ptr[(n1.ndx % 3) as usize] as usize];
        left -= 2;
        right = n3.ndx;
        if flag == 0 {
            scr_mod = bias_score(tinf, n3);
        } else if flag == 1 {
            score = n3.cscore + n3.sscore + intergenic_mod(n3, n2, st);
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype != STOP {
        if n2.stop_val - 2 >= n1.ndx + 2 {
            return None;
        }
        ovlp = (n1.ndx + 2) - (n2.stop_val - 2) + 1;
        if ovlp >= MAX_OPP_OVLP {
            return None;
        }
        if (n1.ndx + 2 - n2.stop_val - 2 + 1) >= (n2.ndx - n1.ndx + 3 + 1) {
            return None;
        }
        let bnd = if n1.traceb == -1 { 0 } else { nod[n1.traceb as usize].ndx };
        if (n1.ndx + 2 - n2.stop_val - 2 + 1) >= (n2.stop_val - 3 - bnd + 1) {
            return None;
        }
        left = n2.stop_val - 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, n2);
        } else if flag == 1 {
            score = n2.cscore + n2.sscore - 0.15 * st;
        }
    }
    if flag == 0 {
        score = ((right - left + 1 - (ovlp * 2)) as f64) * scr_mod;
    }
    Some((n1.score + score, maxfr))
}

/// intergenic_mod for same-strand, non-adjacent, non-overlapping pairs
/// (3'fwd->5'fwd with left<right, 5'rev->3'rev): depends only on distance.
#[inline]
fn dist_table(st: f64, flag: i32) -> ([f64; 181], f64) {
    let mut t = [0.0f64; 181];
    if flag != 1 {
        return (t, 0.0);
    }
    for (d, slot) in t.iter_mut().enumerate() {
        let dist = d as i32;
        let mut rval = 0.0f64;
        if dist > 3 * OPER_DIST {
            rval -= 0.15 * st;
        } else if dist <= OPER_DIST || (dist as f64) < 0.25 * OPER_DIST as f64 {
            rval += (2.0 - (dist as f64) / OPER_DIST as f64) * 0.15 * st;
        }
        *slot = rval;
    }
    let mut far = 0.0f64;
    far -= 0.15 * st;
    (t, far)
}

/// Best-candidate accumulator implementing upstream's sequential `>=` rule.
#[derive(Clone, Copy)]
struct Best {
    v: f64,
    j: i64,
    mf: i32,
}

impl Best {
    #[inline(always)]
    fn offer(&mut self, v: f64, j: usize, mf: i32) {
        let j = j as i64;
        if v > self.v || (v == self.v && j > self.j) {
            self.v = v;
            self.j = j;
            self.mf = mf;
        }
    }
}

#[inline]
fn range_in(list: &[u32], lo: usize, hi: usize) -> (usize, usize) {
    let a = list.partition_point(|&x| (x as usize) < lo);
    let b = list.partition_point(|&x| (x as usize) < hi);
    (a, b)
}

/// Sliding-window argmax of fl(s_j + c) with "largest j wins ties".
/// Elements are inserted in increasing j; an element dominated by a later one
/// with s >= its s can never be the answer and is dropped.
struct MaxDeque {
    buf: Vec<(f64, u32)>,
    head: usize,
}

impl MaxDeque {
    fn new() -> Self {
        MaxDeque { buf: Vec::new(), head: 0 }
    }
    #[inline(always)]
    fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }
    #[inline(always)]
    fn push(&mut self, s: f64, j: u32) {
        if s.is_nan() {
            return;
        }
        while self.buf.len() > self.head && self.buf[self.buf.len() - 1].0 <= s {
            self.buf.pop();
        }
        self.buf.push((s, j));
    }
    #[inline(always)]
    fn evict(&mut self, min: usize) {
        while self.head < self.buf.len() && (self.buf[self.head].1 as usize) < min {
            self.head += 1;
        }
        if self.head > 4096 && self.head * 2 > self.buf.len() {
            self.buf.drain(..self.head);
            self.head = 0;
        }
    }
    /// Returns (v, j, position-in-walk-chain-end) of the best fl(s+c).
    #[inline(always)]
    fn query(&self, c: f64) -> Option<(f64, u32)> {
        if self.head >= self.buf.len() {
            return None;
        }
        let v = self.buf[self.head].0 + c;
        let mut k = self.head;
        while k + 1 < self.buf.len() && self.buf[k + 1].0 + c == v {
            k += 1;
        }
        Some((v, self.buf[k].1))
    }
}

/// Sliding-window argmax of values `v` indexed by `(j, pos)` with
/// "largest j wins ties" and monotonic eviction by `pos <= cutoff`.
/// Since each element's full value `v` is pushed directly (no query offset),
/// `buf[head]` is strictly greater than all subsequent entries: O(1) query.
struct MaxDequePos {
    buf: Vec<(f64, u32, i32)>,
    head: usize,
}

impl MaxDequePos {
    fn new() -> Self {
        MaxDequePos { buf: Vec::new(), head: 0 }
    }
    #[inline(always)]
    fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }
    #[inline(always)]
    fn push(&mut self, v: f64, j: u32, pos: i32) {
        if v.is_nan() {
            return;
        }
        while self.buf.len() > self.head && self.buf[self.buf.len() - 1].0 <= v {
            self.buf.pop();
        }
        self.buf.push((v, j, pos));
    }
    #[inline(always)]
    fn evict_le(&mut self, cutoff: i32) {
        while self.head < self.buf.len() && self.buf[self.head].2 <= cutoff {
            self.head += 1;
        }
        if self.head > 4096 && self.head * 2 > self.buf.len() {
            self.buf.drain(..self.head);
            self.head = 0;
        }
    }
    #[inline(always)]
    fn top(&self) -> Option<(f64, u32)> {
        if self.head < self.buf.len() {
            let e = self.buf[self.head];
            Some((e.0, e.1))
        } else {
            None
        }
    }
}

/// Precomputed model-independent overlapping-start candidates for non-edge STOP
/// nodes (CSR layout). Only stops with >= 1 overlapping candidate are stored.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct OvlpCand {
    pub j: u32,
    /// bits 0..2 = frame (0..3), bit 2 = is_adj (ndx1+2==ndx2 || ndx1-1==ndx2)
    pub flags: u8,
    /// distance in 0..=60 when bonus applies, or 255 when bonus is 0.0
    pub dist_bonus: u8,
    pub _pad: u16,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct OvlpStop {
    pub stop: u32,
    pub off: u32,
    pub end: u32,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct DqEntry {
    pub v: f64,
    pub j: u32,
    pub pos: i32,
}

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_OVLP_ID: AtomicU64 = AtomicU64::new(1);

pub struct OvlpPlan {
    pub id: u64,
    pub nn: usize,
    pub stops: Vec<OvlpStop>,
    pub cands: Vec<OvlpCand>,
}

impl OvlpPlan {
    pub fn new(lite: &[crate::mscore::Lite]) -> OvlpPlan {
        use crate::mscore::{F_EDGE, F_FWD, F_STOP};
        let nn = lite.len() as i32;
        let mut stops = Vec::new();
        let mut cands = Vec::new();
        for i in 0..nn as usize {
            let li = &lite[i];
            if (li.flags & F_STOP == 0) || (li.flags & F_EDGE != 0) {
                continue;
            }
            let ni_ndx = li.ndx;
            let off = cands.len() as u32;
            if li.flags & F_FWD != 0 {
                let mut j = i as i32 + 3;
                while j >= 0 {
                    let ju = j as usize;
                    if j >= nn || lite[ju].ndx > ni_ndx + 2 {
                        j -= 1;
                        continue;
                    }
                    if lite[ju].ndx + MAX_SAM_OVLP < ni_ndx {
                        break;
                    }
                    let lj = &lite[ju];
                    if (lj.flags & F_FWD != 0) && (lj.flags & F_STOP == 0) && lj.stop_val > ni_ndx {
                        let fr = (lj.ndx % 3) as u8;
                        let adj = (ni_ndx + 2 == lj.ndx || ni_ndx - 1 == lj.ndx) as u8;
                        let dist = (ni_ndx - lj.ndx).abs();
                        // f1 && f2 && ni_ndx + 2 >= lj.ndx is always true here, so ovlp == 1.0
                        let dist_bonus = if (dist as f64) < 0.25 * OPER_DIST as f64 { dist as u8 } else { 255 };
                        cands.push(OvlpCand { j: ju as u32, flags: fr | (adj << 2), dist_bonus, _pad: 0 });
                    }
                    j -= 1;
                }
            } else {
                let mut j = i as i32 - 3;
                while j < nn {
                    if j < 0 || lite[j as usize].ndx < ni_ndx - 2 {
                        j += 1;
                        continue;
                    }
                    let ju = j as usize;
                    if lite[ju].ndx - MAX_SAM_OVLP > ni_ndx {
                        break;
                    }
                    let lj = &lite[ju];
                    if (lj.flags & F_FWD == 0) && (lj.flags & F_STOP == 0) && lj.stop_val < ni_ndx {
                        let fr = (lj.ndx % 3) as u8;
                        let adj = (lj.ndx + 2 == ni_ndx || lj.ndx - 1 == ni_ndx) as u8;
                        let dist = (lj.ndx - ni_ndx).abs();
                        let ovlp = lj.ndx >= ni_ndx + 2;
                        let dist_bonus = if (dist <= OPER_DIST && !ovlp) || (dist as f64) < 0.25 * OPER_DIST as f64 {
                            dist as u8
                        } else {
                            255
                        };
                        cands.push(OvlpCand { j: ju as u32, flags: fr | (adj << 2), dist_bonus, _pad: 0 });
                    }
                    j += 1;
                }
            }
            let end = cands.len() as u32;
            if end > off {
                stops.push(OvlpStop { stop: i as u32, off, end });
            }
        }
        OvlpPlan { id: NEXT_OVLP_ID.fetch_add(1, Ordering::Relaxed), nn: lite.len(), stops, cands }
    }
}

/// Model-independent DP structure of a node list.
/// Lightweight CPU representation: stores only `kind`, `pos_in_list`, `min`,
/// `ft`/`ft_ndx`, `rs`/`rs_ndx`, and per-RS FT overlap ranges (`rs_ft`).
/// `FT <- FS`, `FT <- FT`, `RT <- RT`, and `RS <- RT` are all O(1) during the
/// forward sweep without precomputed predecessor range arrays.
pub struct DpPlan {
    kind: Vec<u8>,
    pos_in_list: Vec<u32>,
    min: Vec<u32>,
    ft: Vec<u32>,
    rs: Vec<u32>,
    ft_ndx: Vec<i32>,
    rs_ndx: Vec<i32>,
    /// Per RS node (indexed by pos_in_list[i]): [lo, hi] slice into `ft` with sv-3 <= ft_ndx < hi_lim
    rs_ft: Vec<[u32; 2]>,
    /// Optional legacy fields populated only for `flag == 0` (single-genome training).
    fs3: [Vec<u32>; 3],
    r: Vec<[(u32, u32); 3]>,
}

#[inline(always)]
fn kind_of_lite(l: &crate::mscore::Lite) -> u8 {
    use crate::mscore::{F_FWD, F_STOP};
    match (l.flags & F_FWD != 0, l.flags & F_STOP != 0) {
        (true, false) => FS,
        (true, true) => FT,
        (false, false) => RS,
        (false, true) => RT,
    }
}

#[inline]
fn lower_bound_lite_ndx(lite: &[crate::mscore::Lite], hi: usize, x: i32) -> usize {
    let (mut lo, mut hi) = (0usize, hi);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if lite[mid].ndx < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn window_start_lite(lite: &[crate::mscore::Lite], i: usize) -> usize {
    use crate::dprog::MAX_NODE_DIST;
    use crate::mscore::{F_FWD, F_STOP};
    let mut min: i64 = if i < MAX_NODE_DIST { 0 } else { (i - MAX_NODE_DIST) as i64 };
    let li = &lite[i];
    let fwd = li.flags & F_FWD != 0;
    let is_stop = li.flags & F_STOP != 0;
    let giant = ((!fwd && !is_stop) || (fwd && is_stop)) && lite[min as usize].ndx >= li.stop_val;
    if giant {
        return lower_bound_lite_ndx(lite, i, li.stop_val - 3);
    }
    if min < MAX_NODE_DIST as i64 {
        min = 0;
    } else {
        min -= MAX_NODE_DIST as i64;
    }
    min as usize
}

impl DpPlan {
    /// Lightweight CPU DP plan directly from `Lite` (zero 176-byte `Node`s, minimal binary searches).
    pub fn new_lite(lite: &[crate::mscore::Lite]) -> DpPlan {
        let nn = lite.len();
        let mut kind = Vec::with_capacity(nn);
        let mut pos_in_list = vec![0u32; nn];
        let mut ft = Vec::new();
        let mut rs = Vec::new();
        let mut ft_ndx = Vec::new();
        let mut rs_ndx = Vec::new();
        let mut min = Vec::with_capacity(nn);
        let mut rs_ft = Vec::new();
        let mut p_min_ft = 0usize;
        for (i, l) in lite.iter().enumerate() {
            let k = kind_of_lite(l);
            kind.push(k);
            let m = window_start_lite(lite, i);
            min.push(m as u32);
            if k == RS {
                // Only RS needs an FT overlap range [sv - 3, hi_lim) within [lo, i)
                let cur_ft = ft.len();
                let sv = l.stop_val;
                let lo_ft = if m >= i {
                    cur_ft
                } else {
                    while p_min_ft < cur_ft && (ft[p_min_ft] as usize) < m {
                        p_min_ft += 1;
                    }
                    let base = if p_min_ft > 0 && (ft[p_min_ft - 1] as usize) >= m {
                        ft.partition_point(|&x| (x as usize) < m)
                    } else {
                        p_min_ft
                    };
                    base + ft_ndx[base..cur_ft].partition_point(|&x| x < sv - 3)
                };
                let hi_lim = (sv as i64 + MAX_OPP_OVLP as i64 - 5).min((l.ndx as i64 + sv as i64 + 4).div_euclid(2));
                let hi_ft = lo_ft + ft_ndx[lo_ft..cur_ft].partition_point(|&x| (x as i64) < hi_lim);
                pos_in_list[i] = rs.len() as u32;
                rs.push(i as u32);
                rs_ndx.push(l.ndx);
                rs_ft.push([lo_ft as u32, hi_ft as u32]);
            } else if k == FT {
                pos_in_list[i] = ft.len() as u32;
                ft.push(i as u32);
                ft_ndx.push(l.ndx);
            }
        }
        DpPlan {
            kind,
            pos_in_list,
            min,
            ft,
            rs,
            ft_ndx,
            rs_ndx,
            rs_ft,
            fs3: [Vec::new(), Vec::new(), Vec::new()],
            r: Vec::new(),
        }
    }

    pub fn new(nod: &[Node]) -> DpPlan {
        let nn = nod.len();
        let mut kind = vec![0u8; nn];
        let mut lists: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut fs3: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..nn {
            let k = kind_of(&nod[i]);
            kind[i] = k;
            lists[k as usize].push(i as u32);
            let f = (nod[i].ndx % 3) as usize;
            if k == FS {
                fs3[f].push(i as u32);
            }
        }
        let mut pos_in_list = vec![0u32; nn];
        for l in lists.iter() {
            for (p, &j) in l.iter().enumerate() {
                pos_in_list[j as usize] = p as u32;
            }
        }
        let [_, ft, rs, _] = lists;
        let ft_ndx: Vec<i32> = ft.iter().map(|&j| nod[j as usize].ndx).collect();
        let rs_ndx: Vec<i32> = rs.iter().map(|&j| nod[j as usize].ndx).collect();
        let ndx_all: Vec<i32> = nod.iter().map(|n| n.ndx).collect();
        let mut min = vec![0u32; nn];
        let mut r = vec![[(0u32, 0u32); 3]; nn];
        let mut rs_ft = vec![[0u32; 2]; rs.len()];
        let rng = |l: &[u32], lo: usize, hi: usize| -> (u32, u32) {
            let (a, b) = range_in(l, lo, hi);
            (a as u32, b as u32)
        };
        for i in 0..nn {
            let m = window_start(nod, i);
            min[i] = m as u32;
            let ndx_i = nod[i].ndx;
            let f = (ndx_i % 3) as usize;
            r[i] = match kind[i] {
                FT => {
                    let lb = ndx_all[..i].partition_point(|&x| x < nod[i].stop_val - 3);
                    let lo = m.max(lb);
                    [rng(&fs3[f], lo, i), rng(&ft, lo, i), (0, 0)]
                }
                RS => {
                    let sv = nod[i].stop_val;
                    let lb = ndx_all[..i].partition_point(|&x| x < sv - 3);
                    let lo = m.max(lb);
                    let (a, b) = range_in(&ft, lo, i);
                    let a2 = a + ft_ndx[a..b].partition_point(|&x| x < sv - 3);
                    let b2 = a + ft_ndx[a..b].partition_point(|&x| x < sv + MAX_OPP_OVLP - 5);
                    let rr1 = (a2 as u32, b2.max(a2) as u32);
                    rs_ft[pos_in_list[i] as usize] = [rr1.0, rr1.1];
                    [(0, 0), rr1, (0, 0)]
                }
                _ => [(0, 0); 3],
            };
        }
        DpPlan { kind, pos_in_list, min, ft, rs, ft_ndx, rs_ndx, rs_ft, fs3, r }
    }
}

impl DpPlan {
    /// Append in the flat GPU layout (see cuda/prodigal_cuda.cu PfBatch),
    /// computing full GPU range tables on demand from `lite`.
    #[allow(clippy::too_many_arguments)]
    pub fn export(
        &self,
        lite: &[crate::mscore::Lite],
        kind: &mut Vec<u8>,
        min: &mut Vec<u32>,
        r: &mut Vec<u32>,
        pos: &mut Vec<u32>,
        loff: &mut Vec<u64>,
        list: &mut Vec<u32>,
        lval: &mut Vec<i32>,
    ) {
        let nn = lite.len();
        let mut lists: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut fs3: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut rt3: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..nn {
            let k = self.kind[i];
            lists[k as usize].push(i as u32);
            let f = (lite[i].ndx % 3) as usize;
            if k == FS {
                fs3[f].push(i as u32);
            } else if k == RT {
                rt3[f].push(i as u32);
            }
        }
        let mut pos_all = vec![0u32; nn];
        for l in lists.iter() {
            for (p, &j) in l.iter().enumerate() {
                pos_all[j as usize] = p as u32;
            }
        }
        let [_, ft, rs, rt] = lists;
        let ft_ndx: Vec<i32> = ft.iter().map(|&j| lite[j as usize].ndx).collect();
        let rs_ndx: Vec<i32> = rs.iter().map(|&j| lite[j as usize].ndx).collect();
        let rt_sv: Vec<i32> = rt.iter().map(|&j| lite[j as usize].stop_val).collect();
        let ndx_all: Vec<i32> = lite.iter().map(|l| l.ndx).collect();
        let rng = |l: &[u32], lo: usize, hi: usize| -> (u32, u32) {
            let (a, b) = range_in(l, lo, hi);
            (a as u32, b as u32)
        };
        kind.extend_from_slice(&self.kind);
        min.extend_from_slice(&self.min);
        for i in 0..nn {
            let m = self.min[i] as usize;
            let f = (lite[i].ndx % 3) as usize;
            let rr = match self.kind[i] {
                FS => [rng(&ft, m, i), (0, 0), (0, 0)],
                RT => [rng(&ft, m, i), rng(&rs, m, i), rng(&rt, m, i)],
                FT => {
                    let lb = ndx_all[..i].partition_point(|&x| x < lite[i].stop_val - 3);
                    let lo = m.max(lb);
                    [rng(&fs3[f], lo, i), rng(&ft, lo, i), (0, 0)]
                }
                _ => {
                    let sv = lite[i].stop_val;
                    let lb = ndx_all[..i].partition_point(|&x| x < sv - 3);
                    let lo = m.max(lb);
                    let (a, b) = range_in(&ft, lo, i);
                    let a2 = a + ft_ndx[a..b].partition_point(|&x| x < sv - 3);
                    let b2 = a + ft_ndx[a..b].partition_point(|&x| x < sv + MAX_OPP_OVLP - 5);
                    [rng(&rt3[f], lo, i), (a2 as u32, b2.max(a2) as u32), (0, 0)]
                }
            };
            for &(a, b) in &rr {
                r.push(a);
                r.push(b);
            }
        }
        pos.extend_from_slice(&pos_all);
        let l9: [(&Vec<u32>, Option<&Vec<i32>>); 9] = [
            (&ft, Some(&ft_ndx)),
            (&rs, Some(&rs_ndx)),
            (&rt, Some(&rt_sv)),
            (&fs3[0], None),
            (&fs3[1], None),
            (&fs3[2], None),
            (&rt3[0], None),
            (&rt3[1], None),
            (&rt3[2], None),
        ];
        for (l, v) in l9 {
            list.extend_from_slice(l);
            match v {
                Some(v) => lval.extend_from_slice(v),
                None => lval.resize(lval.len() + l.len(), 0),
            }
            loff.push(list.len() as u64);
        }
    }

    /// |ft| + |rs| (per-pair list scratch of the GPU DP).
    pub fn list_scratch(&self) -> usize {
        self.ft.len() + self.rs.len()
    }
}

/// Reusable heap scratch for `dprog_with_scratch` and `dprog_lite_score`.
pub struct DpScratch {
    ft_sc: Vec<f64>,
    ft_bnd: Vec<i32>,
    rs_sc: Vec<f64>,
    pub cs_ss: Vec<f64>,
    dq_buf: Vec<DqEntry>,
    d_fs_ft: MaxDeque,
    d_fs_rs: MaxDeque,
    d_rt_rs: MaxDeque,
    d_rt_ft: MaxDeque,
    d_ft_ft: [MaxDequePos; 3],
    pub star_ptr: Vec<[i32; 3]>,
    star_ovlp_id: u64,
    star_nn: usize,
    pub score: Vec<f64>,
    pub traceb: Vec<i32>,
}

impl DpScratch {
    /// Reset `star_ptr[..nn]` to `[-1; 3]` once before evaluating models on a
    /// `Group` so stops with zero overlapping starts stay `[-1; 3]` across all
    /// models without re-clearing on every model.
    #[inline]
    pub fn reset_star_ptr(&mut self, nn: usize) {
        if self.star_ptr.len() < nn {
            self.star_ptr.resize(nn, [-1; 3]);
        }
        self.star_ptr[..nn].fill([-1; 3]);
        self.star_ovlp_id = 0;
        self.star_nn = nn;
    }
}

impl Default for DpScratch {
    fn default() -> Self {
        DpScratch {
            ft_sc: Vec::new(),
            ft_bnd: Vec::new(),
            rs_sc: Vec::new(),
            cs_ss: Vec::new(),
            dq_buf: Vec::new(),
            d_fs_ft: MaxDeque::new(),
            d_fs_rs: MaxDeque::new(),
            d_rt_rs: MaxDeque::new(),
            d_rt_ft: MaxDeque::new(),
            d_ft_ft: [MaxDequePos::new(), MaxDequePos::new(), MaxDequePos::new()],
            star_ptr: Vec::new(),
            star_ovlp_id: 0,
            star_nn: 0,
            score: Vec::new(),
            traceb: Vec::new(),
        }
    }
}

pub fn dprog(nod: &mut [Node], tinf: &Training, flag: i32) -> i32 {
    let plan = DpPlan::new(nod);
    let mut sc = DpScratch::default();
    dprog_with_scratch(nod, tinf, flag, &plan, &mut sc)
}

pub fn dprog_with(nod: &mut [Node], tinf: &Training, flag: i32, plan: &DpPlan) -> i32 {
    let mut sc = DpScratch::default();
    dprog_with_scratch(nod, tinf, flag, plan, &mut sc)
}

#[inline]
fn check_deque() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var_os("PF_CHECK_DEQUE").is_some())
}

pub fn dprog_with_scratch(nod: &mut [Node], tinf: &Training, flag: i32, plan: &DpPlan, sc: &mut DpScratch) -> i32 {
    let nn = nod.len();
    if nn == 0 {
        return -1;
    }
    for n in nod.iter_mut() {
        n.score = 0.0;
        n.traceb = -1;
        n.tracef = -1;
    }
    let st = tinf.st_wt;
    let (tab, far) = dist_table(st, flag);
    let kind = &plan.kind;
    let (ft, rs) = (&plan.ft, &plan.rs);
    let (ft_ndx, rs_ndx) = (&plan.ft_ndx, &plan.rs_ndx);
    let pos_in_list = &plan.pos_in_list;
    // score of finalized node, -inf when it cannot be a predecessor (traceb==-1)
    sc.ft_sc.clear();
    sc.ft_sc.resize(ft.len(), f64::NEG_INFINITY);
    sc.rs_sc.clear();
    sc.rs_sc.resize(rs.len(), f64::NEG_INFINITY);
    sc.d_fs_ft.clear();
    sc.d_fs_rs.clear();
    sc.d_rt_rs.clear();
    sc.d_rt_ft.clear();
    for d in &mut sc.d_ft_ft {
        d.clear();
    }
    let ft_sc = &mut sc.ft_sc;
    let rs_sc = &mut sc.rs_sc;
    let d_fs_ft = &mut sc.d_fs_ft;
    let d_fs_rs = &mut sc.d_fs_rs;
    let d_rt_rs = &mut sc.d_rt_rs;
    let d_rt_ft = &mut sc.d_rt_ft;
    let d_ft_ft = &mut sc.d_ft_ft;
    let (mut p_fs_ft, mut p_fs_rs, mut p_rt_rs, mut p_rt_ft) = (0usize, 0usize, 0usize, 0usize);
    let (mut cur_ft, mut cur_rs, mut p_rt_min_ft) = (0usize, 0usize, 0usize);
    let mut last_rt: [(i32, i32); 3] = [(-1, i32::MIN); 3];
    let mut best_fs_sv = [i32::MIN; 3];
    let mut best_fs_v = [f64::NEG_INFINITY; 3];
    let mut best_fs_j = [-1i64; 3];
    let check = check_deque();

    for i in 0..nn {
        let min = plan.min[i] as usize;
        let mut best = Best { v: 0.0, j: -1, mf: nod[i].ov_mark };
        let ki = kind[i];
        let ndx_i = nod[i].ndx;
        match ki {
            FS => {
                while p_fs_ft < cur_ft && ft_ndx[p_fs_ft] < ndx_i - 180 {
                    if ft_sc[p_fs_ft] > f64::NEG_INFINITY {
                        d_fs_ft.push(ft_sc[p_fs_ft], ft[p_fs_ft]);
                    }
                    p_fs_ft += 1;
                }
                d_fs_ft.evict(min);
                if let Some((v, j)) = d_fs_ft.query(far) {
                    best.offer(v, j as usize, -1);
                }
                for p in p_fs_ft..cur_ft {
                    if (ft[p] as usize) < min {
                        continue;
                    }
                    let nj = ft_ndx[p];
                    if nj + 2 >= ndx_i {
                        continue;
                    }
                    let s = ft_sc[p];
                    if s == f64::NEG_INFINITY {
                        continue;
                    }
                    let d = (ndx_i - nj) as usize;
                    let sc = if d > 180 { far } else { tab[d] };
                    best.offer(s + sc, ft[p] as usize, -1);
                }
                while p_fs_rs < cur_rs {
                    if rs_sc[p_fs_rs] > f64::NEG_INFINITY && rs_ndx[p_fs_rs] < ndx_i {
                        d_fs_rs.push(rs_sc[p_fs_rs], rs[p_fs_rs]);
                    }
                    p_fs_rs += 1;
                }
                d_fs_rs.evict(min);
                if let Some((v, j)) = d_fs_rs.query(far) {
                    best.offer(v, j as usize, -1);
                }
            }
            RT => {
                let star_ptr = nod[i].star_ptr;
                let mut svs = [i32::MIN; 3];
                let mut has_star = false;
                for k in 0..3 {
                    if star_ptr[k] != -1 {
                        svs[k] = nod[star_ptr[k] as usize].stop_val;
                        has_star = true;
                    }
                }
                let right = ndx_i - 2;
                while p_rt_ft < cur_ft && ft_ndx[p_rt_ft] + 2 < right {
                    if ft_sc[p_rt_ft] > f64::NEG_INFINITY {
                        d_rt_ft.push(ft_sc[p_rt_ft], ft[p_rt_ft]);
                    }
                    p_rt_ft += 1;
                }
                d_rt_ft.evict(min);
                while p_rt_min_ft < cur_ft && (ft[p_rt_min_ft] as usize) < min {
                    p_rt_min_ft += 1;
                }
                if !has_star {
                    if let Some((v, j)) = d_rt_ft.query(far) {
                        best.offer(v, j as usize, -1);
                    }
                } else {
                    let is_near = |nj: i32| -> bool {
                        let left = nj + 2;
                        svs.iter().any(|&sv| sv != i32::MIN && {
                            let ov = left - sv + 3;
                            ov > 0 && ov < MAX_OPP_OVLP
                        })
                    };
                    let mut fallback = false;
                    if let Some((v, j)) = d_rt_ft.query(far) {
                        if is_near(nod[j as usize].ndx) {
                            fallback = true;
                        } else {
                            best.offer(v, j as usize, -1);
                        }
                    }
                    let (a, b) = (p_rt_min_ft, cur_ft);
                    if fallback {
                        for p in a..b {
                            let s = ft_sc[p];
                            if s == f64::NEG_INFINITY {
                                continue;
                            }
                            let nj = ft_ndx[p];
                            if nj + 2 >= right {
                                continue;
                            }
                            let j = ft[p] as usize;
                            if is_near(nj) {
                                if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                                    best.offer(v, j, mf);
                                }
                            } else {
                                best.offer(s + far, j, -1);
                            }
                        }
                    } else {
                        for &sv in svs.iter() {
                            if sv == i32::MIN {
                                continue;
                            }
                            let lo_ndx = sv - 4;
                            let hi_ndx = sv + 195;
                            let pa = a + ft_ndx[a..b].partition_point(|&x| x < lo_ndx);
                            let pb = a + ft_ndx[a..b].partition_point(|&x| x < hi_ndx);
                            for p in pa..pb {
                                let nj = ft_ndx[p];
                                if nj + 2 >= right || ft_sc[p] == f64::NEG_INFINITY {
                                    continue;
                                }
                                let first_sv = svs.iter().position(|&s2| s2 != i32::MIN && {
                                    let ov = nj + 2 - s2 + 3;
                                    ov > 0 && ov < MAX_OPP_OVLP
                                });
                                if svs[first_sv.unwrap()] != sv {
                                    continue;
                                }
                                let j = ft[p] as usize;
                                if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                                    best.offer(v, j, mf);
                                }
                            }
                        }
                    }
                }
                while p_rt_rs < cur_rs && rs_ndx[p_rt_rs] < ndx_i - 180 {
                    if rs_sc[p_rt_rs] > f64::NEG_INFINITY {
                        d_rt_rs.push(rs_sc[p_rt_rs], rs[p_rt_rs]);
                    }
                    p_rt_rs += 1;
                }
                d_rt_rs.evict(min);
                if let Some((v, j)) = d_rt_rs.query(far) {
                    best.offer(v, j as usize, -1);
                }
                for p in p_rt_rs..cur_rs {
                    if (rs[p] as usize) < min {
                        continue;
                    }
                    let nj = rs_ndx[p];
                    if nj >= right {
                        continue;
                    }
                    let s = rs_sc[p];
                    if s == f64::NEG_INFINITY {
                        continue;
                    }
                    let d = (ndx_i - nj) as usize;
                    let sc = if d > 180 { far } else { tab[d] };
                    best.offer(s + sc, rs[p] as usize, -1);
                }
                // 3'rev -> 3'rev operons: at most 1 RT per frame can have stop_val > ndx_i
                for fr_j in 0..3 {
                    let (ji, sv_j) = last_rt[fr_j];
                    if ji < min as i32 || sv_j <= ndx_i {
                        continue;
                    }
                    if star_ptr[fr_j] == -1 {
                        continue;
                    }
                    if let Some((v, mf)) = conn(nod, ji as usize, i, tinf, flag) {
                        best.offer(v, ji as usize, mf);
                    }
                }
            }
            FT => {
                let fr_i = (ndx_i % 3) as usize;
                if flag == 1 {
                    if best_fs_sv[fr_i] == ndx_i {
                        best.offer(best_fs_v[fr_i], best_fs_j[fr_i] as usize, -1);
                    }
                    d_ft_ft[fr_i].evict_le(nod[i].stop_val);
                    if let Some((v, j)) = d_ft_ft[fr_i].top() {
                        best.offer(v, j as usize, -1);
                    }
                } else {
                    let rr = plan.r[i];
                    for (l, (a, b)) in [(&plan.fs3[fr_i], rr[0]), (ft, rr[1])] {
                        for &j in &l[a as usize..b as usize] {
                            let j = j as usize;
                            if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                                best.offer(v, j, mf);
                            }
                        }
                    }
                }
            }
            _ => {
                // RS <- same-frame RT (at most 1: last_rt[fr_i]) + FT overlap band
                let fr_i = (ndx_i % 3) as usize;
                let sv_i = nod[i].stop_val;
                let (ji, sv_j) = last_rt[fr_i];
                if ji >= min as i32 && sv_j > ndx_i && nod[ji as usize].ndx >= sv_i - 3 {
                    if let Some((v, mf)) = conn(nod, ji as usize, i, tinf, flag) {
                        best.offer(v, ji as usize, mf);
                    }
                }
                let [a, b] = plan.rs_ft[pos_in_list[i] as usize];
                for &j in &ft[a as usize..b as usize] {
                    let j = j as usize;
                    if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                        best.offer(v, j, mf);
                    }
                }
            }
        }
        if check {
            let mut b2 = Best { v: 0.0, j: -1, mf: nod[i].ov_mark };
            for j in min..i {
                if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                    b2.offer(v, j, mf);
                }
            }
            assert!(b2.j == best.j && b2.mf == best.mf && (b2.v == best.v || (b2.j == -1)), "dp mismatch at {i}");
        }
        if best.j >= 0 {
            let n = &mut nod[i];
            n.score = best.v;
            n.traceb = best.j as i32;
            n.ov_mark = best.mf;
        }
        match ki {
            FS => {
                if flag == 1 {
                    let fr = (ndx_i % 3) as usize;
                    let sv = nod[i].stop_val;
                    let v = nod[i].score + (nod[i].cscore + nod[i].sscore);
                    if sv != best_fs_sv[fr] {
                        best_fs_sv[fr] = sv;
                        best_fs_v[fr] = v;
                        best_fs_j[fr] = i as i64;
                    } else if v >= best_fs_v[fr] {
                        best_fs_v[fr] = v;
                        best_fs_j[fr] = i as i64;
                    }
                }
            }
            FT => {
                let ok_sc = if nod[i].traceb != -1 { nod[i].score } else { f64::NEG_INFINITY };
                ft_sc[cur_ft] = ok_sc;
                cur_ft += 1;
                if flag == 1 && nod[i].traceb != -1 {
                    let sp = nod[i].star_ptr;
                    for fr in 0..3 {
                        let p3i = sp[fr];
                        if p3i != -1 {
                            let n3 = &nod[p3i as usize];
                            let v = nod[i].score + (n3.cscore + n3.sscore + intergenic_mod(&nod[i], n3, st));
                            d_ft_ft[fr].push(v, i as u32, ndx_i);
                        }
                    }
                }
            }
            RS => {
                let ok_sc = if nod[i].traceb != -1 { nod[i].score } else { f64::NEG_INFINITY };
                rs_sc[cur_rs] = ok_sc;
                cur_rs += 1;
            }
            _ => {
                last_rt[(ndx_i % 3) as usize] = (i as i32, nod[i].stop_val);
            }
        }
    }
    dprog_finish(nod)
}

/// Compact flag==1 DP scoring returning only the best path score (matches `meta_eval` bit-for-bit).
/// Expects `dp.cs_ss[..nn]` to already hold `cscore[i] + sscore[i]` (produced
/// directly by `pf_score_starts_screen`), and dispatches to the portable C11
/// kernel `pf_dprog_lite_score` (61..=180 mid deques, contiguous `ft_bnd`,
/// pre-allocated zero-realloc deque arena).
pub fn dprog_lite_score(
    lite: &[crate::mscore::Lite],
    sc: &crate::mscore::Scores,
    st: f64,
    plan: &DpPlan,
    ovlp: &OvlpPlan,
    dp: &mut DpScratch,
) -> f64 {
    let nn = lite.len();
    if nn == 0 {
        return 0.0;
    }
    let _b = crate::pool::prof::a(8);
    if dp.score.len() < nn {
        dp.score.resize(nn, 0.0);
    }
    if dp.traceb.len() < nn {
        dp.traceb.resize(nn, -1);
    }
    assert_eq!(ovlp.nn, nn, "OvlpPlan node count mismatch");
    if dp.star_ovlp_id != ovlp.id || dp.star_nn != nn {
        dp.reset_star_ptr(nn);
        dp.star_ovlp_id = ovlp.id;
        dp.star_nn = nn;
    }
    let nft = plan.ft.len();
    let nrs = plan.rs.len();
    if dp.ft_sc.len() < nft {
        dp.ft_sc.resize(nft, f64::NEG_INFINITY);
    }
    if dp.ft_bnd.len() < nft {
        dp.ft_bnd.resize(nft, 0);
    }
    if dp.rs_sc.len() < nrs {
        dp.rs_sc.resize(nrs, f64::NEG_INFINITY);
    }
    let need_dq = 6 * nft + 3 * nrs;
    if dp.dq_buf.len() < need_dq {
        dp.dq_buf.resize(need_dq, DqEntry::default());
    }
    assert!(dp.cs_ss.len() >= nn && sc.rscore.len() >= nn && sc.uscore.len() >= nn);
    unsafe {
        crate::simd::pf_dprog_lite_score(
            lite.as_ptr(),
            nn,
            dp.cs_ss.as_ptr(),
            sc.rscore.as_ptr(),
            sc.uscore.as_ptr(),
            st,
            plan.kind.as_ptr(),
            plan.min.as_ptr(),
            plan.ft.as_ptr(),
            plan.ft_ndx.as_ptr(),
            nft,
            plan.rs.as_ptr(),
            plan.rs_ndx.as_ptr(),
            plan.rs_ft.as_ptr() as *const u32,
            nrs,
            ovlp.stops.as_ptr(),
            ovlp.stops.len(),
            ovlp.cands.as_ptr(),
            dp.score.as_mut_ptr(),
            dp.traceb.as_mut_ptr(),
            dp.star_ptr.as_mut_ptr(),
            dp.ft_sc.as_mut_ptr(),
            dp.ft_bnd.as_mut_ptr(),
            dp.rs_sc.as_mut_ptr(),
            dp.dq_buf.as_mut_ptr(),
        )
    }
}
