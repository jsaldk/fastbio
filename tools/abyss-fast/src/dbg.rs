use std::collections::VecDeque;
use std::sync::Mutex;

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
            len: 0,
        }
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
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

struct Graph {
    k: usize,
    mask: u64,
    shift: u32,
    // Partitioned lookup tables mapping canonical kmer -> global node id (u32::MAX if absent).
    p_keys: Vec<Vec<u64>>,
    p_ids: Vec<Vec<u32>>,
    // Flat node arrays indexed by node id.
    keys: Vec<u64>,
    cov_fwd: Vec<u32>,
    cov_rev: Vec<u32>,
    edges: Vec<u8>,
    deleted: Vec<bool>,
}

#[inline(always)]
fn revcomp_kmer(x: u64, k: usize) -> u64 {
    let mut r = x;
    r = ((r & 0x3333_3333_3333_3333) << 2) | ((r >> 2) & 0x3333_3333_3333_3333);
    r = ((r & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((r >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
    r = r.swap_bytes();
    (!r) >> (64 - 2 * k)
}

#[inline]
fn revcomp_mask(m: u8) -> u8 {
    // A(0)<->T(3), C(1)<->G(2)
    ((m & 1) << 3) | ((m & 2) << 1) | ((m & 4) >> 1) | ((m & 8) >> 3)
}

#[inline]
fn part_of(h: u64) -> usize {
    ((h >> 57) as usize) & PART_MASK
}

impl Graph {
    fn from_parts(k: usize, parts: Vec<PartTable>, threads: usize) -> Self {
        let mask = (1u64 << (2 * k)) - 1;
        let shift = (2 * (k - 1)) as u32;

        // Sort entries and build per-partition lookup tables in parallel.
        let built: Vec<(Vec<u64>, Vec<u32>, Vec<(u64, u32, u32, u8)>)> = {
            let n_workers = threads.max(1).min(NUM_PARTS);
            let mut results: Vec<Option<(Vec<u64>, Vec<u32>, Vec<(u64, u32, u32, u8)>)>> =
                (0..NUM_PARTS).map(|_| None).collect();
            let parts_ref = &parts;
            let chunk = (NUM_PARTS + n_workers - 1) / n_workers;
            let part_slices: Vec<Vec<(usize, Vec<u64>, Vec<u32>, Vec<(u64, u32, u32, u8)>)>> =
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for w in 0..n_workers {
                        let st = w * chunk;
                        let en = (st + chunk).min(NUM_PARTS);
                        if st >= en {
                            continue;
                        }
                        handles.push(s.spawn(move || {
                            let mut local = Vec::with_capacity(en - st);
                            for pi in st..en {
                                let pt = &parts_ref[pi];
                                let mut entries: Vec<(u64, u32, u32, u8)> =
                                    Vec::with_capacity(pt.len);
                                for i in 0..pt.keys.len() {
                                    let key = pt.keys[i];
                                    if key != EMPTY_KEY {
                                        entries.push((
                                            key,
                                            pt.cov_fwd[i],
                                            pt.cov_rev[i],
                                            pt.edges[i],
                                        ));
                                    }
                                }
                                entries.sort_unstable_by_key(|e| e.0);
                                let cap = pt.keys.len();
                                let pmask = cap - 1;
                                let mut pk = vec![EMPTY_KEY; cap];
                                let mut pid = vec![u32::MAX; cap];
                                for (local_idx, &(key, _, _, _)) in entries.iter().enumerate() {
                                    let mut slot = (fast_hash(key) as usize) & pmask;
                                    while pk[slot] != EMPTY_KEY {
                                        slot = (slot + 1) & pmask;
                                    }
                                    pk[slot] = key;
                                    pid[slot] = local_idx as u32;
                                }
                                local.push((pi, pk, pid, entries));
                            }
                            local
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
            for grp in part_slices {
                for (pi, pk, pid, entries) in grp {
                    results[pi] = Some((pk, pid, entries));
                }
            }
            results.into_iter().map(|o| o.unwrap()).collect()
        };
        drop(parts);

        let total_nodes: usize = built.iter().map(|b| b.2.len()).sum();
        let mut p_keys = Vec::with_capacity(NUM_PARTS);
        let mut p_ids = Vec::with_capacity(NUM_PARTS);
        let mut keys = Vec::with_capacity(total_nodes);
        let mut cov_fwd = Vec::with_capacity(total_nodes);
        let mut cov_rev = Vec::with_capacity(total_nodes);
        let mut edges = Vec::with_capacity(total_nodes);

        for (pk, mut pid, entries) in built {
            let base = keys.len() as u32;
            for (key, cf, cr, ed) in entries {
                keys.push(key);
                cov_fwd.push(cf);
                cov_rev.push(cr);
                edges.push(ed);
            }
            for id in &mut pid {
                if *id != u32::MAX {
                    *id += base;
                }
            }
            p_keys.push(pk);
            p_ids.push(pid);
        }

        let deleted = vec![false; keys.len()];
        Self {
            k,
            mask,
            shift,
            p_keys,
            p_ids,
            keys,
            cov_fwd,
            cov_rev,
            edges,
            deleted,
        }
    }

    #[inline(always)]
    fn find(&self, canon: u64) -> Option<u32> {
        let h = fast_hash(canon);
        let p = part_of(h);
        let pk = &self.p_keys[p];
        let pmask = pk.len() - 1;
        let mut slot = (h as usize) & pmask;
        loop {
            let cur = pk[slot];
            if cur == canon {
                let nid = self.p_ids[p][slot];
                if !self.deleted[nid as usize] {
                    return Some(nid);
                }
                return None;
            }
            if cur == EMPTY_KEY {
                return None;
            }
            slot = (slot + 1) & pmask;
        }
    }

    #[inline]
    fn orient(&self, x: u64) -> (u64, bool) {
        let r = revcomp_kmer(x, self.k);
        if x < r { (x, false) } else { (r, true) }
    }

    #[inline]
    fn cov(&self, nid: u32) -> u32 {
        self.cov_fwd[nid as usize].saturating_add(self.cov_rev[nid as usize])
    }

    #[inline]
    fn out_neighbors(&self, x: u64, nid: u32, is_rev: bool) -> ([u64; 4], [u32; 4], usize) {
        let raw = self.edges[nid as usize];
        let mask = if !is_rev { raw & 0xF } else { revcomp_mask((raw >> 4) & 0xF) };
        let mut xs = [0u64; 4];
        let mut ids = [0u32; 4];
        let mut n = 0usize;
        if mask != 0 {
            let base_x = (x << 2) & self.mask;
            for b in 0..4u8 {
                if (mask & (1u8 << b)) != 0 {
                    let y = base_x | (b as u64);
                    let (cy, _) = self.orient(y);
                    if let Some(yid) = self.find(cy) {
                        xs[n] = y;
                        ids[n] = yid;
                        n += 1;
                    }
                }
            }
        }
        (xs, ids, n)
    }

    #[inline]
    fn in_neighbors(&self, x: u64, nid: u32, is_rev: bool) -> ([u64; 4], [u32; 4], usize) {
        let raw = self.edges[nid as usize];
        let mask = if !is_rev { (raw >> 4) & 0xF } else { revcomp_mask(raw & 0xF) };
        let mut xs = [0u64; 4];
        let mut ids = [0u32; 4];
        let mut n = 0usize;
        if mask != 0 {
            let base_x = x >> 2;
            for b in 0..4u8 {
                if (mask & (1u8 << b)) != 0 {
                    let y = base_x | ((b as u64) << self.shift);
                    let (cy, _) = self.orient(y);
                    if let Some(yid) = self.find(cy) {
                        xs[n] = y;
                        ids[n] = yid;
                        n += 1;
                    }
                }
            }
        }
        (xs, ids, n)
    }

    #[inline]
    fn out_deg(&self, x: u64, nid: u32, is_rev: bool) -> usize {
        self.out_neighbors(x, nid, is_rev).2
    }

    #[inline]
    fn in_deg(&self, x: u64, nid: u32, is_rev: bool) -> usize {
        self.in_neighbors(x, nid, is_rev).2
    }

    fn erode_tips(&mut self, erode: u32, erode_strand: u32) -> usize {
        if erode <= 1 && erode_strand <= 1 {
            return 0;
        }
        let mut q = VecDeque::new();
        for nid in 0..self.keys.len() as u32 {
            if self.deleted[nid as usize] {
                continue;
            }
            let cov = self.cov(nid);
            let cf = self.cov_fwd[nid as usize];
            let cr = self.cov_rev[nid as usize];
            let weak = cov < erode || cf < erode_strand || cr < erode_strand;
            if weak {
                let c = self.keys[nid as usize];
                if self.in_deg(c, nid, false) == 0 || self.out_deg(c, nid, false) == 0 {
                    q.push_back(nid);
                }
            }
        }

        let mut removed = 0usize;
        while let Some(nid) = q.pop_front() {
            if self.deleted[nid as usize] {
                continue;
            }
            let c = self.keys[nid as usize];
            let ind = self.in_deg(c, nid, false);
            let outd = self.out_deg(c, nid, false);
            if ind != 0 && outd != 0 {
                continue;
            }
            let cov = self.cov(nid);
            let cf = self.cov_fwd[nid as usize];
            let cr = self.cov_rev[nid as usize];
            if cov >= erode && cf >= erode_strand && cr >= erode_strand {
                continue;
            }

            let (ins, in_ids, ni) = self.in_neighbors(c, nid, false);
            let (outs, out_ids, no) = self.out_neighbors(c, nid, false);
            self.deleted[nid as usize] = true;
            removed += 1;

            for i in 0..ni {
                let yid = in_ids[i];
                if !self.deleted[yid as usize] {
                    let y = ins[i];
                    let (_, yrev) = self.orient(y);
                    if self.in_deg(y, yid, yrev) == 0 || self.out_deg(y, yid, yrev) == 0 {
                        let yc = self.cov(yid);
                        if yc < erode
                            || self.cov_fwd[yid as usize] < erode_strand
                            || self.cov_rev[yid as usize] < erode_strand
                        {
                            q.push_back(yid);
                        }
                    }
                }
            }
            for i in 0..no {
                let yid = out_ids[i];
                if !self.deleted[yid as usize] {
                    let y = outs[i];
                    let (_, yrev) = self.orient(y);
                    if self.in_deg(y, yid, yrev) == 0 || self.out_deg(y, yid, yrev) == 0 {
                        let yc = self.cov(yid);
                        if yc < erode
                            || self.cov_fwd[yid as usize] < erode_strand
                            || self.cov_rev[yid as usize] < erode_strand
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
            for nid in 0..self.keys.len() as u32 {
                if self.deleted[nid as usize] {
                    continue;
                }
                let c = self.keys[nid as usize];
                let ind = self.in_deg(c, nid, false);
                let outd = self.out_deg(c, nid, false);
                let (mut cur_x, mut cur_id, mut cur_rev) = if ind == 0 && outd == 1 {
                    (c, nid, false)
                } else if outd == 0 && ind == 1 {
                    (revcomp_kmer(c, self.k), nid, true)
                } else {
                    continue;
                };

                let mut path = Vec::with_capacity(limit + 1);
                path.push(cur_id);
                let mut is_tip = false;

                while path.len() <= limit {
                    let (outs, out_ids, no) = self.out_neighbors(cur_x, cur_id, cur_rev);
                    if no == 0 {
                        // Isolated tiny component <= limit
                        is_tip = true;
                        break;
                    }
                    if no != 1 {
                        // Branches away from tip before hitting a junction
                        break;
                    }
                    let nx = outs[0];
                    let n_id = out_ids[0];
                    let (_, n_rev) = self.orient(nx);
                    let n_in = self.in_deg(nx, n_id, n_rev);
                    if n_in > 1 {
                        // Connects to a junction; confirm it's a true tip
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

            if !to_delete.is_empty() {
                for id in to_delete {
                    if !self.deleted[id as usize] {
                        self.deleted[id as usize] = true;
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
        // Returns (node_ids, oriented_kmers, cov_sum) for each maximal non-branching unitig.
        let mut visited = vec![false; self.keys.len()];
        let mut unitigs = Vec::new();

        for start_id in 0..self.keys.len() as u32 {
            if self.deleted[start_id as usize] || visited[start_id as usize] {
                continue;
            }
            visited[start_id as usize] = true;

            let start_c = self.keys[start_id as usize];
            // Walk backward
            let mut back_ids = Vec::new();
            let mut back_xs = Vec::new();
            let mut cur_x = start_c;
            let mut cur_id = start_id;
            let mut cur_rev = false;
            loop {
                let (ins, in_ids, ni) = self.in_neighbors(cur_x, cur_id, cur_rev);
                if ni != 1 {
                    break;
                }
                let px = ins[0];
                let pid = in_ids[0];
                if pid == start_id || visited[pid as usize] {
                    break;
                }
                let (_, prev) = self.orient(px);
                if self.out_deg(px, pid, prev) != 1 {
                    break;
                }
                visited[pid as usize] = true;
                back_ids.push(pid);
                back_xs.push(px);
                cur_x = px;
                cur_id = pid;
                cur_rev = prev;
            }

            // Walk forward
            let mut fwd_ids = Vec::new();
            let mut fwd_xs = Vec::new();
            cur_x = start_c;
            cur_id = start_id;
            cur_rev = false;
            loop {
                let (outs, out_ids, no) = self.out_neighbors(cur_x, cur_id, cur_rev);
                if no != 1 {
                    break;
                }
                let nx = outs[0];
                let nid = out_ids[0];
                if nid == start_id || visited[nid as usize] {
                    break;
                }
                let (_, nrev) = self.orient(nx);
                if self.in_deg(nx, nid, nrev) != 1 {
                    break;
                }
                visited[nid as usize] = true;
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
                    if !self.deleted[id as usize] {
                        self.deleted[id as usize] = true;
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

        for nid in 0..self.keys.len() as u32 {
            if self.deleted[nid as usize] {
                continue;
            }
            let c = self.keys[nid as usize];
            for dir in 0..2 {
                let (x, is_rev) = if dir == 0 {
                    (c, false)
                } else {
                    (revcomp_kmer(c, self.k), true)
                };
                let (outs, out_ids, no) = self.out_neighbors(x, nid, is_rev);
                if no < 2 {
                    continue;
                }

                // Trace simple linear branches from each outgoing edge.
                let mut branches: Vec<(u32, Vec<u32>, f64)> = Vec::with_capacity(no);
                for bi in 0..no {
                    let mut bx = outs[bi];
                    let mut bid = out_ids[bi];
                    let (_, mut brev) = self.orient(bx);
                    let mut path = Vec::new();
                    let mut cov_sum = 0u64;
                    let mut end_node = None;

                    for _ in 0..max_kmers {
                        if self.in_deg(bx, bid, brev) > 1 {
                            end_node = Some(bid);
                            break;
                        }
                        if path.contains(&bid) {
                            break;
                        }
                        path.push(bid);
                        cov_sum += self.cov(bid) as u64;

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
                            branches.push((en, path, mean_cov));
                        }
                    }
                }

                if branches.len() < 2 {
                    continue;
                }

                // Group branches by reconvergence node id.
                branches.sort_unstable_by_key(|b| b.0);
                let mut i = 0usize;
                while i < branches.len() {
                    let target = branches[i].0;
                    let mut j = i + 1;
                    while j < branches.len() && branches[j].0 == target {
                        j += 1;
                    }
                    if j - i >= 2 {
                        // Keep the highest mean-coverage branch, delete the rest.
                        let mut best = i;
                        for m in (i + 1)..j {
                            if branches[m].2 > branches[best].2 {
                                best = m;
                            }
                        }
                        for m in i..j {
                            if m != best {
                                let mut any = false;
                                for &id in &branches[m].1 {
                                    if !self.deleted[id as usize] {
                                        self.deleted[id as usize] = true;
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

        // Deterministic sort: longest first, then lexicographical.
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

    // Locate first true local minimum (error valley) in coverage histogram to separate
    // sequencing errors from a genuine genomic coverage peak (require >= 2x rebound
    // above valley floor and non-trivial mass past the valley so low-coverage tail
    // noise never shifts the median upward).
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
    let est_per_part = (reads.data.len() / (NUM_PARTS * 2)).max(1024).next_power_of_two();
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
    let parts = if let Some(g) = gpu {
        build_parts_gpu(reads, cfg.k, g)?
    } else {
        build_parts_cpu(reads, cfg.k, cfg.threads)
    };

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

    let mut graph = Graph::from_parts(cfg.k, parts, cfg.threads);

    let mut eroded_kmers = graph.erode_tips(erode, erode_strand);
    let mut pruned_tips = graph.prune_tips(trim_len);
    let low_cov_removed = graph.remove_low_cov_unitigs(cov_thresh);
    eroded_kmers += graph.erode_tips(erode, erode_strand);
    pruned_tips += graph.prune_tips(trim_len);
    let bubbles_popped = graph.pop_bubbles(bubble_len);

    let unitigs = graph.emit_unitigs();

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
