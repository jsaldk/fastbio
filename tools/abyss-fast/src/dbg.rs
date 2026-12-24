use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

use crate::cli::Config;
use crate::gpu::GpuCtx;
use crate::seqio::ReadSet;
use crate::simd;

#[inline(always)]
fn fast_hash(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const NUM_PARTS: usize = 128;
const PART_MASK: usize = NUM_PARTS - 1;
const SLOT_BITS: u32 = 25;
const SLOT_MASK: u32 = (1u32 << SLOT_BITS) - 1;
const EMPTY_KEY: u64 = u64::MAX;
const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];

#[derive(Clone, Copy)]
struct PendingRec {
    key: u64,
    cov_fwd: u32,
    cov_rev: u32,
    edges: u8,
}

struct PartTable {
    keys: Vec<u64>,
    cov_fwd: Vec<u32>,
    cov_rev: Vec<u32>,
    edges: Vec<u8>,
    deleted: Vec<u64>,
    len: usize,
}

impl PartTable {
    fn new(init_cap: usize) -> Self {
        let cap = init_cap.max(1024).next_power_of_two();
        Self {
            keys: vec![EMPTY_KEY; cap],
            cov_fwd: vec![0u32; cap],
            cov_rev: vec![0u32; cap],
            edges: vec![0u8; cap],
            deleted: Vec::new(),
            len: 0,
        }
    }

    fn init_deleted(&mut self) {
        let words = (self.keys.len() + 63) / 64;
        self.deleted = vec![0u64; words];
    }

    #[inline(always)]
    fn is_deleted(&self, slot: usize) -> bool {
        (self.deleted[slot >> 6] >> (slot & 63)) & 1 != 0
    }

    #[inline(always)]
    fn set_deleted(&mut self, slot: usize) -> bool {
        let w = &mut self.deleted[slot >> 6];
        let bit = 1u64 << (slot & 63);
        if (*w & bit) != 0 {
            return false;
        }
        *w |= bit;
        true
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        assert!(new_cap <= (SLOT_MASK as usize) + 1, "partition capacity overflow");
        let mask = new_cap - 1;
        let mut nk = vec![EMPTY_KEY; new_cap];
        let mut nf = vec![0u32; new_cap];
        let mut nr = vec![0u32; new_cap];
        let mut ne = vec![0u8; new_cap];
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            if k == EMPTY_KEY {
                continue;
            }
            let mut idx = (fast_hash(k) as usize) & mask;
            while nk[idx] != EMPTY_KEY {
                idx = (idx + 1) & mask;
            }
            nk[idx] = k;
            nf[idx] = self.cov_fwd[i];
            nr[idx] = self.cov_rev[i];
            ne[idx] = self.edges[i];
        }
        self.keys = nk;
        self.cov_fwd = nf;
        self.cov_rev = nr;
        self.edges = ne;
    }

    #[inline]
    fn insert(&mut self, key: u64, cf: u32, cr: u32, ed: u8) {
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mask = self.keys.len() - 1;
        let mut idx = (fast_hash(key) as usize) & mask;
        loop {
            let cur = self.keys[idx];
            if cur == key {
                self.cov_fwd[idx] = self.cov_fwd[idx].saturating_add(cf);
                self.cov_rev[idx] = self.cov_rev[idx].saturating_add(cr);
                self.edges[idx] |= ed;
                return;
            }
            if cur == EMPTY_KEY {
                self.keys[idx] = key;
                self.cov_fwd[idx] = cf;
                self.cov_rev[idx] = cr;
                self.edges[idx] = ed;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
}

#[inline(always)]
fn pack_id(part: usize, slot: usize) -> u32 {
    ((part as u32) << SLOT_BITS) | (slot as u32)
}

#[inline(always)]
fn unpack_id(nid: u32) -> (usize, usize) {
    ((nid >> SLOT_BITS) as usize, (nid & SLOT_MASK) as usize)
}

struct Graph {
    k: usize,
    mask: u64,
    shift: u32,
    parts: Vec<PartTable>,
}

#[inline(always)]
fn revcomp_kmer(x: u64, k: usize) -> u64 {
    let mut r = x;
    r = ((r & 0x3333_3333_3333_3333) << 2) | ((r >> 2) & 0x3333_3333_3333_3333);
    r = ((r & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((r >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
    r = r.swap_bytes();
    (!r) >> (64 - 2 * k)
}

#[inline(always)]
fn revcomp_mask(m: u8) -> u8 {
    ((m & 1) << 3) | ((m & 2) << 1) | ((m & 4) >> 1) | ((m & 8) >> 3)
}

#[inline(always)]
fn part_of(h: u64) -> usize {
    ((h >> 57) as usize) & PART_MASK
}

impl Graph {
    fn from_parts(k: usize, mut parts: Vec<PartTable>) -> Self {
        let mask = (1u64 << (2 * k)) - 1;
        let shift = (2 * (k - 1)) as u32;
        for pt in &mut parts {
            pt.init_deleted();
        }
        Self { k, mask, shift, parts }
    }

    #[inline(always)]
    fn is_live(&self, nid: u32) -> bool {
        let (p, s) = unpack_id(nid);
        !self.parts[p].is_deleted(s)
    }

    #[inline(always)]
    fn key_of(&self, nid: u32) -> u64 {
        let (p, s) = unpack_id(nid);
        self.parts[p].keys[s]
    }

    #[inline(always)]
    fn cov_fwd_of(&self, nid: u32) -> u32 {
        let (p, s) = unpack_id(nid);
        self.parts[p].cov_fwd[s]
    }

    #[inline(always)]
    fn cov_rev_of(&self, nid: u32) -> u32 {
        let (p, s) = unpack_id(nid);
        self.parts[p].cov_rev[s]
    }

    #[inline(always)]
    fn edges_of(&self, nid: u32) -> u8 {
        let (p, s) = unpack_id(nid);
        self.parts[p].edges[s]
    }

    #[inline(always)]
    fn cov(&self, nid: u32) -> u32 {
        let (p, s) = unpack_id(nid);
        let pt = &self.parts[p];
        pt.cov_fwd[s].saturating_add(pt.cov_rev[s])
    }

    #[inline(always)]
    fn find(&self, canon: u64) -> Option<u32> {
        let h = fast_hash(canon);
        let p = part_of(h);
        let pt = &self.parts[p];
        let pmask = pt.keys.len() - 1;
        let mut slot = (h as usize) & pmask;
        loop {
            let cur = pt.keys[slot];
            if cur == canon {
                if !pt.is_deleted(slot) {
                    return Some(pack_id(p, slot));
                }
                return None;
            }
            if cur == EMPTY_KEY {
                return None;
            }
            slot = (slot + 1) & pmask;
        }
    }

    #[inline(always)]
    fn orient(&self, x: u64) -> (u64, bool) {
        let r = revcomp_kmer(x, self.k);
        if x < r { (x, false) } else { (r, true) }
    }

    #[inline(always)]
    fn out_mask(&self, nid: u32, is_rev: bool) -> u8 {
        let raw = self.edges_of(nid);
        if !is_rev { raw & 0xF } else { revcomp_mask((raw >> 4) & 0xF) }
    }

    #[inline(always)]
    fn in_mask(&self, nid: u32, is_rev: bool) -> u8 {
        let raw = self.edges_of(nid);
        if !is_rev { (raw >> 4) & 0xF } else { revcomp_mask(raw & 0xF) }
    }

    #[inline(always)]
    fn out_deg_fast(&self, nid: u32, is_rev: bool) -> u32 {
        self.out_mask(nid, is_rev).count_ones()
    }

    #[inline(always)]
    fn in_deg_fast(&self, nid: u32, is_rev: bool) -> u32 {
        self.in_mask(nid, is_rev).count_ones()
    }

    #[inline]
    fn out_neighbors(&self, x: u64, nid: u32, is_rev: bool) -> ([u64; 4], [u32; 4], usize) {
        let mask = self.out_mask(nid, is_rev);
        let mut xs = [0u64; 4];
        let mut ids = [0u32; 4];
        let mut n = 0usize;
        if mask != 0 {
            let base_x = (x << 2) & self.mask;
            let mut m = mask;
            while m != 0 {
                let b = m.trailing_zeros() as u8;
                m &= m - 1;
                let y = base_x | (b as u64);
                let (cy, _) = self.orient(y);
                if let Some(yid) = self.find(cy) {
                    xs[n] = y;
                    ids[n] = yid;
                    n += 1;
                }
            }
        }
        (xs, ids, n)
    }

    #[inline]
    fn in_neighbors(&self, x: u64, nid: u32, is_rev: bool) -> ([u64; 4], [u32; 4], usize) {
        let mask = self.in_mask(nid, is_rev);
        let mut xs = [0u64; 4];
        let mut ids = [0u32; 4];
        let mut n = 0usize;
        if mask != 0 {
            let base_x = x >> 2;
            let mut m = mask;
            while m != 0 {
                let b = m.trailing_zeros() as u8;
                m &= m - 1;
                let y = base_x | ((b as u64) << self.shift);
                let (cy, _) = self.orient(y);
                if let Some(yid) = self.find(cy) {
                    xs[n] = y;
                    ids[n] = yid;
                    n += 1;
                }
            }
        }
        (xs, ids, n)
    }

    #[inline]
    fn delete_and_unlink(&mut self, nid: u32) -> Option<([u64; 4], [u32; 4], usize, [u64; 4], [u32; 4], usize)> {
        let (p, s) = unpack_id(nid);
        if !self.parts[p].set_deleted(s) {
            return None;
        }
        let c = self.parts[p].keys[s];
        let raw = self.parts[p].edges[s];
        self.parts[p].edges[s] = 0;

        let out_m = raw & 0xF;
        let in_m = (raw >> 4) & 0xF;

        let mut ins = [0u64; 4];
        let mut in_ids = [0u32; 4];
        let mut ni = 0usize;
        let mut outs = [0u64; 4];
        let mut out_ids = [0u32; 4];
        let mut no = 0usize;

        if out_m != 0 {
            let base_x = (c << 2) & self.mask;
            let lost = ((c >> self.shift) & 3) as u8;
            let mut m = out_m;
            while m != 0 {
                let b = m.trailing_zeros() as u8;
                m &= m - 1;
                let y = base_x | (b as u64);
                let (cy, yrev) = self.orient(y);
                if let Some(yid) = self.find(cy) {
                    let clr = if !yrev { 1u8 << (4 + lost) } else { 1u8 << (lost ^ 3) };
                    let (yp, ys) = unpack_id(yid);
                    self.parts[yp].edges[ys] &= !clr;
                    outs[no] = y;
                    out_ids[no] = yid;
                    no += 1;
                }
            }
        }

        if in_m != 0 {
            let base_x = c >> 2;
            let lost = (c & 3) as u8;
            let mut m = in_m;
            while m != 0 {
                let b = m.trailing_zeros() as u8;
                m &= m - 1;
                let y = base_x | ((b as u64) << self.shift);
                let (cy, yrev) = self.orient(y);
                if let Some(yid) = self.find(cy) {
                    let clr = if !yrev { 1u8 << lost } else { 1u8 << (4 + (lost ^ 3)) };
                    let (yp, ys) = unpack_id(yid);
                    self.parts[yp].edges[ys] &= !clr;
                    ins[ni] = y;
                    in_ids[ni] = yid;
                    ni += 1;
                }
            }
        }

        Some((ins, in_ids, ni, outs, out_ids, no))
    }

    fn erode_tips(&mut self, erode: u32, erode_strand: u32) -> usize {
        if erode <= 1 && erode_strand <= 1 {
            return 0;
        }
        let mut q = VecDeque::new();
        for p in 0..self.parts.len() {
            let pt = &self.parts[p];
            for s in 0..pt.keys.len() {
                let c = pt.keys[s];
                if c == EMPTY_KEY || pt.is_deleted(s) {
                    continue;
                }
                let raw = pt.edges[s];
                if (raw & 0xF) != 0 && (raw >> 4) != 0 {
                    continue;
                }
                let cf = pt.cov_fwd[s];
                let cr = pt.cov_rev[s];
                if cf.saturating_add(cr) < erode || cf < erode_strand || cr < erode_strand {
                    q.push_back(pack_id(p, s));
                }
            }
        }

        let mut removed = 0usize;
        while let Some(nid) = q.pop_front() {
            if !self.is_live(nid) {
                continue;
            }
            if self.in_deg_fast(nid, false) != 0 && self.out_deg_fast(nid, false) != 0 {
                continue;
            }
            let cf = self.cov_fwd_of(nid);
            let cr = self.cov_rev_of(nid);
            if cf.saturating_add(cr) >= erode && cf >= erode_strand && cr >= erode_strand {
                continue;
            }

            if let Some((_ins, in_ids, ni, _outs, out_ids, no)) = self.delete_and_unlink(nid) {
                removed += 1;
                for i in 0..ni {
                    let yid = in_ids[i];
                    if self.in_deg_fast(yid, false) == 0 || self.out_deg_fast(yid, false) == 0 {
                        let ycf = self.cov_fwd_of(yid);
                        let ycr = self.cov_rev_of(yid);
                        if ycf.saturating_add(ycr) < erode
                            || ycf < erode_strand
                            || ycr < erode_strand
                        {
                            q.push_back(yid);
                        }
                    }
                }
                for i in 0..no {
                    let yid = out_ids[i];
                    if self.in_deg_fast(yid, false) == 0 || self.out_deg_fast(yid, false) == 0 {
                        let ycf = self.cov_fwd_of(yid);
                        let ycr = self.cov_rev_of(yid);
                        if ycf.saturating_add(ycr) < erode
                            || ycf < erode_strand
                            || ycr < erode_strand
                        {
                            q.push_back(yid);
                        }
                    }
                }
            }
        }
        removed
    }

    fn prune_tips(&mut self, max_len: usize) -> usize {
        if max_len == 0 {
            return 0;
        }
        let mut total_removed = 0usize;
        let mut limit = 1usize;
        while limit <= max_len {
            let mut to_delete = Vec::new();
            for p in 0..self.parts.len() {
                let pt = &self.parts[p];
                for s in 0..pt.keys.len() {
                    let c = pt.keys[s];
                    if c == EMPTY_KEY || pt.is_deleted(s) {
                        continue;
                    }
                    let raw = pt.edges[s];
                    let outd = (raw & 0xF).count_ones();
                    let ind = (raw >> 4).count_ones();
                    let (mut cur_x, mut cur_id, mut cur_rev) = if ind == 0 && outd == 1 {
                        (c, pack_id(p, s), false)
                    } else if outd == 0 && ind == 1 {
                        (revcomp_kmer(c, self.k), pack_id(p, s), true)
                    } else {
                        continue;
                    };

                    let mut path = Vec::with_capacity(limit + 1);
                    path.push(cur_id);
                    let mut is_tip = false;

                    while path.len() <= limit {
                        let (outs, out_ids, no) = self.out_neighbors(cur_x, cur_id, cur_rev);
                        if no == 0 {
                            is_tip = true;
                            break;
                        }
                        if no != 1 {
                            break;
                        }
                        let nx = outs[0];
                        let n_id = out_ids[0];
                        let (_, n_rev) = self.orient(nx);
                        if self.in_deg_fast(n_id, n_rev) > 1 {
                            is_tip = true;
                            break;
                        }
                        if path.contains(&n_id) {
                            break;
                        }
                        path.push(n_id);
                        cur_x = nx;
                        cur_id = n_id;
                        cur_rev = n_rev;
                    }

                    if is_tip && path.len() <= limit {
                        to_delete.extend_from_slice(&path);
                    }
                }
            }

            if !to_delete.is_empty() {
                for id in to_delete {
                    if self.delete_and_unlink(id).is_some() {
                        total_removed += 1;
                    }
                }
            }

            if limit == max_len {
                break;
            }
            limit = (limit * 2).min(max_len);
        }
        total_removed
    }

    fn compact_unitigs(&self) -> Vec<(Vec<u32>, Vec<u64>, u64)> {
        let mut visited: Vec<Vec<u64>> = self
            .parts
            .iter()
            .map(|pt| vec![0u64; (pt.keys.len() + 63) / 64])
            .collect();
        let mut unitigs = Vec::new();

        for p in 0..self.parts.len() {
            let pt = &self.parts[p];
            for s in 0..pt.keys.len() {
                let start_c = pt.keys[s];
                if start_c == EMPTY_KEY || pt.is_deleted(s) {
                    continue;
                }
                if (visited[p][s >> 6] >> (s & 63)) & 1 != 0 {
                    continue;
                }
                visited[p][s >> 6] |= 1u64 << (s & 63);
                let start_id = pack_id(p, s);

                let mut back_ids = Vec::new();
                let mut back_xs = Vec::new();
                let mut cur_x = start_c;
                let mut cur_id = start_id;
                let mut cur_rev = false;
                loop {
                    if self.in_deg_fast(cur_id, cur_rev) != 1 {
                        break;
                    }
                    let (ins, in_ids, ni) = self.in_neighbors(cur_x, cur_id, cur_rev);
                    if ni != 1 {
                        break;
                    }
                    let px = ins[0];
                    let pid = in_ids[0];
                    if pid == start_id {
                        break;
                    }
                    let (pp, ps) = unpack_id(pid);
                    if (visited[pp][ps >> 6] >> (ps & 63)) & 1 != 0 {
                        break;
                    }
                    let (_, prev) = self.orient(px);
                    if self.out_deg_fast(pid, prev) != 1 {
                        break;
                    }
                    visited[pp][ps >> 6] |= 1u64 << (ps & 63);
                    back_ids.push(pid);
                    back_xs.push(px);
                    cur_x = px;
                    cur_id = pid;
                    cur_rev = prev;
                }

                let mut fwd_ids = Vec::new();
                let mut fwd_xs = Vec::new();
                cur_x = start_c;
                cur_id = start_id;
                cur_rev = false;
                loop {
                    if self.out_deg_fast(cur_id, cur_rev) != 1 {
                        break;
                    }
                    let (outs, out_ids, no) = self.out_neighbors(cur_x, cur_id, cur_rev);
                    if no != 1 {
                        break;
                    }
                    let nx = outs[0];
                    let nid = out_ids[0];
                    if nid == start_id {
                        break;
                    }
                    let (np, ns) = unpack_id(nid);
                    if (visited[np][ns >> 6] >> (ns & 63)) & 1 != 0 {
                        break;
                    }
                    let (_, nrev) = self.orient(nx);
                    if self.in_deg_fast(nid, nrev) != 1 {
                        break;
                    }
                    visited[np][ns >> 6] |= 1u64 << (ns & 63);
                    fwd_ids.push(nid);
                    fwd_xs.push(nx);
                    cur_x = nx;
                    cur_id = nid;
                    cur_rev = nrev;
                }

                let mut u_ids = Vec::with_capacity(back_ids.len() + 1 + fwd_ids.len());
                let mut u_xs = Vec::with_capacity(back_xs.len() + 1 + fwd_xs.len());
                for i in (0..back_ids.len()).rev() {
                    u_ids.push(back_ids[i]);
                    u_xs.push(back_xs[i]);
                }
                u_ids.push(start_id);
                u_xs.push(start_c);
                u_ids.extend_from_slice(&fwd_ids);
                u_xs.extend_from_slice(&fwd_xs);

                let cov_sum: u64 = u_ids.iter().map(|&id| self.cov(id) as u64).sum();
                unitigs.push((u_ids, u_xs, cov_sum));
            }
        }
        unitigs
    }

    fn remove_low_cov_unitigs(&mut self, min_cov: f64) -> usize {
        if min_cov <= 0.0 {
            return 0;
        }
        let unitigs = self.compact_unitigs();
        let mut removed = 0usize;
        for (u_ids, _u_xs, cov_sum) in unitigs {
            let mean = cov_sum as f64 / u_ids.len() as f64;
            if mean < min_cov {
                for id in u_ids {
                    if self.delete_and_unlink(id).is_some() {
                        removed += 1;
                    }
                }
            }
        }
        removed
    }

    fn pop_bubbles(&mut self, max_bubble_bp: usize) -> usize {
        if max_bubble_bp == 0 {
            return 0;
        }
        let max_kmers = max_bubble_bp.saturating_sub(self.k - 1).max(1);
        let mut popped = 0usize;

        for p in 0..self.parts.len() {
            let cap = self.parts[p].keys.len();
            for s in 0..cap {
                let c = self.parts[p].keys[s];
                if c == EMPTY_KEY || self.parts[p].is_deleted(s) {
                    continue;
                }
                let raw = self.parts[p].edges[s];
                let out_cnt = (raw & 0xF).count_ones();
                let in_cnt = (raw >> 4).count_ones();
                if out_cnt < 2 && in_cnt < 2 {
                    continue;
                }
                let nid = pack_id(p, s);
                for dir in 0..2 {
                    let deg = if dir == 0 { out_cnt } else { in_cnt };
                    if deg < 2 {
                        continue;
                    }
                    let (x, is_rev) = if dir == 0 {
                        (c, false)
                    } else {
                        (revcomp_kmer(c, self.k), true)
                    };
                    let (outs, out_ids, no) = self.out_neighbors(x, nid, is_rev);
                    if no < 2 {
                        continue;
                    }

                    let mut branches: Vec<(u64, u32, Vec<u32>, f64)> = Vec::with_capacity(no);
                    for bi in 0..no {
                        let mut bx = outs[bi];
                        let mut bid = out_ids[bi];
                        let (_, mut brev) = self.orient(bx);
                        let mut path = Vec::new();
                        let mut cov_sum = 0u64;
                        let mut end_node = None;

                        for _ in 0..max_kmers {
                            if self.in_deg_fast(bid, brev) > 1 {
                                end_node = Some(bid);
                                break;
                            }
                            if path.contains(&bid) {
                                break;
                            }
                            path.push(bid);
                            cov_sum += self.cov(bid) as u64;

                            if self.out_deg_fast(bid, brev) != 1 {
                                break;
                            }
                            let (nx_arr, nid_arr, nno) = self.out_neighbors(bx, bid, brev);
                            if nno != 1 {
                                break;
                            }
                            bx = nx_arr[0];
                            bid = nid_arr[0];
                            brev = self.orient(bx).1;
                        }

                        if let Some(en) = end_node {
                            if !path.is_empty() {
                                let mean_cov = cov_sum as f64 / path.len() as f64;
                                let first_key = self.key_of(path[0]);
                                branches.push((first_key, en, path, mean_cov));
                            }
                        }
                    }

                    if branches.len() < 2 {
                        continue;
                    }

                    branches.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    let mut i = 0usize;
                    while i < branches.len() {
                        let target = branches[i].1;
                        let mut j = i + 1;
                        while j < branches.len() && branches[j].1 == target {
                            j += 1;
                        }
                        if j - i >= 2 {
                            let mut best = i;
                            for m in (i + 1)..j {
                                if branches[m].3 > branches[best].3 {
                                    best = m;
                                }
                            }
                            for m in i..j {
                                if m != best {
                                    let mut any = false;
                                    for &id in &branches[m].2 {
                                        if self.delete_and_unlink(id).is_some() {
                                            any = true;
                                        }
                                    }
                                    if any {
                                        popped += 1;
                                    }
                                }
                            }
                        }
                        i = j;
                    }
                }
            }
        }
        popped
    }

    fn emit_unitigs(&self) -> Vec<(String, u64)> {
        let raw = self.compact_unitigs();
        let mut out = Vec::with_capacity(raw.len());
        for (_u_ids, u_xs, cov_sum) in raw {
            if u_xs.is_empty() {
                continue;
            }
            let len = self.k + u_xs.len() - 1;
            let mut fwd = Vec::with_capacity(len);
            let first = u_xs[0];
            for pos in (0..self.k).rev() {
                let b = ((first >> (2 * pos)) & 3) as usize;
                fwd.push(BASES[b]);
            }
            for &x in &u_xs[1..] {
                let b = (x & 3) as usize;
                fwd.push(BASES[b]);
            }

            let mut rev = Vec::with_capacity(len);
            for &ch in fwd.iter().rev() {
                let rc = match ch {
                    b'A' => b'T',
                    b'C' => b'G',
                    b'G' => b'C',
                    _ => b'A',
                };
                rev.push(rc);
            }

            let chosen = if fwd <= rev { fwd } else { rev };
            // SAFETY: chosen contains only ASCII A/C/G/T.
            let seq = unsafe { String::from_utf8_unchecked(chosen) };
            out.push((seq, cov_sum));
        }

        out.sort_unstable_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

pub struct AssembleStats {
    pub unique_kmers: usize,
    pub median_cov: u32,
    pub cov_thresh: f64,
    pub erode: u32,
    pub erode_strand: u32,
    pub trim_len: usize,
    pub bubble_len: usize,
    pub eroded_kmers: usize,
    pub pruned_tips: usize,
    pub low_cov_removed: usize,
    pub bubbles_popped: usize,
    pub cov_hist: Vec<(u32, u64)>,
}

fn estimate_coverage(parts: &[PartTable]) -> (u32, f64, Vec<(u32, u64)>) {
    const MAX_BIN: usize = 1024;
    let mut hist = vec![0u64; MAX_BIN + 1];
    let mut total_kmers = 0u64;
    for pt in parts {
        for i in 0..pt.keys.len() {
            if pt.keys[i] == EMPTY_KEY {
                continue;
            }
            let c = pt.cov_fwd[i].saturating_add(pt.cov_rev[i]);
            let bin = (c as usize).min(MAX_BIN);
            hist[bin] += 1;
            total_kmers += 1;
        }
    }

    let pairs: Vec<(u32, u64)> = hist
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, &cnt)| cnt > 0)
        .map(|(cov, &cnt)| (cov as u32, cnt))
        .collect();

    if total_kmers == 0 {
        return (1, 1.0, pairs);
    }

    let non_singleton: u64 = hist[2..=MAX_BIN].iter().sum();
    let mut err_min = 1usize;
    let mut found_valley = false;
    let mut min_val = hist[1];
    let mut min_idx = 1usize;
    for bin in 2..=MAX_BIN {
        if hist[bin] < min_val {
            min_val = hist[bin];
            min_idx = bin;
        } else if min_val > 0 && hist[bin] >= min_val.saturating_mul(2) && min_idx < 20 {
            let mass_above: u64 = hist[min_idx..=MAX_BIN].iter().sum();
            if mass_above.saturating_mul(10) >= non_singleton {
                err_min = min_idx;
                found_valley = true;
                break;
            }
        }
    }

    let solid_start = if found_valley { err_min } else { 2 };
    let mut solid_total = 0u64;
    for bin in solid_start..=MAX_BIN {
        solid_total += hist[bin];
    }
    let median = if solid_total == 0 {
        1u32
    } else {
        let mut acc = 0u64;
        let half = solid_total / 2;
        let mut m = solid_start as u32;
        for bin in solid_start..=MAX_BIN {
            acc += hist[bin];
            if acc >= half {
                m = bin as u32;
                break;
            }
        }
        m
    };

    let c = (median as f64).sqrt().max(1.0);
    (median, c, pairs)
}

#[inline]
fn flush_partition(lock: &Mutex<PartTable>, buf: &mut Vec<PendingRec>) {
    if buf.is_empty() {
        return;
    }
    let mut pt = lock.lock().unwrap();
    for r in buf.drain(..) {
        pt.insert(r.key, r.cov_fwd, r.cov_rev, r.edges);
    }
}

fn build_parts_cpu(reads: &ReadSet, k: usize, threads: usize) -> Vec<PartTable> {
    let n_reads = reads.len();
    let est_per_part = (reads.data.len() / (NUM_PARTS * 4)).max(1024).next_power_of_two();
    let parts: Vec<Mutex<PartTable>> = (0..NUM_PARTS)
        .map(|_| Mutex::new(PartTable::new(est_per_part)))
        .collect();

    let n_workers = threads.max(1).min(n_reads.max(1));
    let chunk_size = (n_reads + n_workers - 1) / n_workers;

    let mask = (1u64 << (2 * k)) - 1;
    let shift = (2 * (k - 1)) as u32;

    std::thread::scope(|s| {
        for w in 0..n_workers {
            let start = w * chunk_size;
            let end = (start + chunk_size).min(n_reads);
            if start >= end {
                continue;
            }
            let parts_ref = &parts;
            s.spawn(move || {
                let mut enc = Vec::with_capacity(512);
                let mut bufs: Vec<Vec<PendingRec>> = (0..NUM_PARTS)
                    .map(|_| Vec::with_capacity(256))
                    .collect();

                for ri in start..end {
                    let seq = reads.read(ri);
                    if seq.len() < k {
                        continue;
                    }
                    simd::encode_2bit_into(seq, &mut enc);

                    let mut fwd = 0u64;
                    let mut rev = 0u64;
                    let mut run = 0usize;
                    let mut prev_b = 4u8;
                    let elen = enc.len();

                    for pos in 0..elen {
                        let b = enc[pos];
                        if b >= 4 {
                            run = 0;
                            fwd = 0;
                            rev = 0;
                            prev_b = 4;
                            continue;
                        }
                        let cb = b ^ 3;
                        fwd = ((fwd << 2) | (b as u64)) & mask;
                        rev = (rev >> 2) | ((cb as u64) << shift);
                        run += 1;
                        if run < k {
                            continue;
                        }

                        let (canon, is_rev) = if fwd < rev { (fwd, false) } else { (rev, true) };
                        let (cf, cr) = if is_rev { (0u32, 1u32) } else { (1u32, 0u32) };

                        let mut cur_edge = 0u8;
                        if run > k && prev_b < 4 {
                            cur_edge |= if !is_rev {
                                1u8 << (4 + prev_b)
                            } else {
                                1u8 << (prev_b ^ 3)
                            };
                        }
                        if pos + 1 < elen {
                            let nb = enc[pos + 1];
                            if nb < 4 {
                                cur_edge |= if !is_rev {
                                    1u8 << nb
                                } else {
                                    1u8 << (4 + (nb ^ 3))
                                };
                            }
                        }

                        let h = fast_hash(canon);
                        let p = part_of(h);
                        bufs[p].push(PendingRec {
                            key: canon,
                            cov_fwd: cf,
                            cov_rev: cr,
                            edges: cur_edge,
                        });
                        if bufs[p].len() >= 256 {
                            flush_partition(&parts_ref[p], &mut bufs[p]);
                        }

                        prev_b = ((fwd >> shift) & 3) as u8;
                    }
                }

                for p in 0..NUM_PARTS {
                    flush_partition(&parts_ref[p], &mut bufs[p]);
                }
            });
        }
    });

    parts.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

fn build_parts_gpu(reads: &ReadSet, k: usize, gpu: &GpuCtx) -> Result<Vec<PartTable>, String> {
    let batch = gpu.count_kmers(&reads.data, &reads.offsets, k)?;
    let n = batch.keys.len();
    let est_per_part = (n / NUM_PARTS).max(1024).next_power_of_two();
    let mut parts: Vec<PartTable> = (0..NUM_PARTS)
        .map(|_| PartTable::new(est_per_part))
        .collect();
    for i in 0..n {
        let key = batch.keys[i];
        let p = part_of(fast_hash(key));
        parts[p].insert(key, batch.cov_fwd[i], batch.cov_rev[i], batch.edges[i]);
    }
    Ok(parts)
}

pub fn assemble(
    reads: &ReadSet,
    cfg: &Config,
    gpu: Option<&GpuCtx>,
) -> Result<(Vec<(String, u64)>, AssembleStats), String> {
    let t0 = Instant::now();
    let parts = if let Some(g) = gpu {
        build_parts_gpu(reads, cfg.k, g)?
    } else {
        build_parts_cpu(reads, cfg.k, cfg.threads)
    };
    let t_count = t0.elapsed();

    let unique_kmers: usize = parts.iter().map(|p| p.len).sum();
    let (median_cov, auto_c, cov_hist) = estimate_coverage(&parts);
    let cov_thresh = cfg.coverage.unwrap_or(auto_c);
    let erode = cfg.erode.unwrap_or_else(|| cov_thresh.round().max(1.0) as u32);
    let has_both_strands = parts.iter().any(|p| {
        p.keys
            .iter()
            .zip(p.cov_fwd.iter().zip(p.cov_rev.iter()))
            .any(|(&k, (&cf, &cr))| k != EMPTY_KEY && cf > 0 && cr > 0)
    });
    let erode_strand = cfg.erode_strand.unwrap_or(if has_both_strands && erode >= 4 { 1 } else { 0 });
    let trim_len = cfg.trim_length.unwrap_or(cfg.k);
    let bubble_len = if cfg.no_bubbles {
        0
    } else {
        cfg.bubbles.unwrap_or(3 * cfg.k)
    };

    let mut graph = Graph::from_parts(cfg.k, parts);
    let t_graph = t0.elapsed();

    let mut eroded_kmers = graph.erode_tips(erode, erode_strand);
    let t_erode1 = t0.elapsed();
    let mut pruned_tips = graph.prune_tips(trim_len);
    let t_prune1 = t0.elapsed();
    let low_cov_removed = graph.remove_low_cov_unitigs(cov_thresh);
    let t_lowcov = t0.elapsed();
    eroded_kmers += graph.erode_tips(erode, erode_strand);
    pruned_tips += graph.prune_tips(trim_len);
    let bubbles_popped = graph.pop_bubbles(bubble_len);
    let t_simp = t0.elapsed();

    let unitigs = graph.emit_unitigs();
    let t_emit = t0.elapsed();

    if cfg.verbose {
        eprintln!(
            "abyss-fast: phases count={:.2}s graph={:.2}s erode1={:.2}s prune1={:.2}s lowcov={:.2}s rest={:.2}s emit={:.2}s",
            t_count.as_secs_f64(),
            (t_graph - t_count).as_secs_f64(),
            (t_erode1 - t_graph).as_secs_f64(),
            (t_prune1 - t_erode1).as_secs_f64(),
            (t_lowcov - t_prune1).as_secs_f64(),
            (t_simp - t_lowcov).as_secs_f64(),
            (t_emit - t_simp).as_secs_f64(),
        );
    }

    Ok((
        unitigs,
        AssembleStats {
            unique_kmers,
            median_cov,
            cov_thresh,
            erode,
            erode_strand,
            trim_len,
            bubble_len,
            eroded_kmers,
            pruned_tips,
            low_cov_removed,
            bubbles_popped,
            cov_hist,
        },
    ))
}
