use crate::index::{MinPos, QuerySketch, RefHit, RefIndex};
use crate::params::{compute_min_hits, jaccard_to_ani};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug)]
pub struct FragMapping {
    pub frag_idx: u32,
    pub q_start: u32,
    pub r_seq_id: u32,
    pub r_start: u32,
    pub ani: f64,
}

#[derive(Clone, Debug)]
pub struct PairResult {
    pub query_id: usize,
    pub ref_id: usize,
    pub ani: f64,
    pub mapped_frags: u32,
    pub total_frags: u32,
    pub mappings: Vec<FragMapping>,
}

/// Fast reusable open-addressed u32 -> u32 map with O(1) generation-stamped reset.
/// Used both for Q hash -> sorted index `q_idx` and for per-window intruder deduplication.
struct SmallHashMap {
    keys: Vec<u32>,
    vals: Vec<u32>,
    occupied: Vec<u32>,
    gen: u32,
    mask: usize,
}

impl SmallHashMap {
    fn new(cap: usize) -> Self {
        let cap = cap.max(64).next_power_of_two();
        Self {
            keys: vec![0; cap],
            vals: vec![0; cap],
            occupied: vec![0; cap],
            gen: 1,
            mask: cap - 1,
        }
    }

    #[inline]
    fn clear(&mut self, min_items: usize) {
        let needed = (min_items.saturating_mul(4)).max(64).next_power_of_two();
        if needed > self.keys.len() {
            self.keys.resize(needed, 0);
            self.vals.resize(needed, 0);
            self.occupied.resize(needed, 0);
            self.mask = needed - 1;
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.occupied.fill(0);
            self.gen = 1;
        }
    }

    fn reset_with_sorted(&mut self, items: &[u32]) {
        self.clear(items.len());
        let g = self.gen;
        let mask = self.mask;
        for (val, &h) in items.iter().enumerate() {
            let mut idx = ((h as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
            loop {
                if self.occupied[idx] != g {
                    self.occupied[idx] = g;
                    self.keys[idx] = h;
                    self.vals[idx] = val as u32;
                    break;
                }
                if self.keys[idx] == h {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    #[inline]
    fn get(&self, h: u32) -> Option<u32> {
        let g = self.gen;
        let mask = self.mask;
        let mut idx = ((h as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
        loop {
            if unsafe { *self.occupied.get_unchecked(idx) } != g {
                return None;
            }
            if unsafe { *self.keys.get_unchecked(idx) } == h {
                return Some(unsafe { *self.vals.get_unchecked(idx) });
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Returns existing value or computes `f()`, inserts it, and returns it.
    #[inline]
    fn get_or_insert_with<F: FnOnce() -> u32>(&mut self, h: u32, f: F) -> u32 {
        let g = self.gen;
        let mask = self.mask;
        let mut idx = ((h as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
        loop {
            if unsafe { *self.occupied.get_unchecked(idx) } != g {
                let val = f();
                unsafe {
                    *self.occupied.get_unchecked_mut(idx) = g;
                    *self.keys.get_unchecked_mut(idx) = h;
                    *self.vals.get_unchecked_mut(idx) = val;
                }
                return val;
            }
            if unsafe { *self.keys.get_unchecked(idx) } == h {
                return unsafe { *self.vals.get_unchecked(idx) };
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Encoded per-minimizer classification for O(1) sliding-k L2 sweep:
/// - `kind == 0`: hash > q_max (ignored)
/// - `kind == 1`: match in Q at index `slot` (0..s)
/// - `kind == 2`: intruder < q_max with rank `rank` (0..s) and unique local id `slot`
#[derive(Clone, Copy, Default)]
struct WinElem {
    kind: u8,
    rank: u16,
    slot: u32,
}

struct MapperScratch {
    q_map: SmallHashMap,
    q_bucket_off: [u16; 257],
    intr_map: SmallHashMap,
    raw_hits: Vec<RefHit>,
    genome_counts: Vec<u32>,
    genome_offsets: Vec<u32>,
    touched_genomes: Vec<u32>,
    qualifying_genomes: Vec<u32>,
    bucketed_hits: Vec<RefHit>,
    /// (seq_id, hit_start_idx, hit_end_idx, peak_pos, max_l1_hits) into `bucketed_hits`
    l1_cands: Vec<(u32, usize, usize, u32, u32)>,
    win_elems: Vec<WinElem>,
    match_refcnt: Vec<u16>,
    intr_refcnt: Vec<u16>,
    intr_at_rank: Vec<u16>,
}

impl MapperScratch {
    fn new(num_refs: usize) -> Self {
        Self {
            q_map: SmallHashMap::new(1024),
            q_bucket_off: [0; 257],
            intr_map: SmallHashMap::new(1024),
            raw_hits: Vec::with_capacity(4096),
            genome_counts: vec![0; num_refs],
            genome_offsets: vec![0; num_refs],
            touched_genomes: Vec::with_capacity(num_refs.min(256)),
            qualifying_genomes: Vec::with_capacity(num_refs.min(256)),
            bucketed_hits: Vec::with_capacity(4096),
            l1_cands: Vec::with_capacity(64),
            win_elems: Vec::with_capacity(1024),
            match_refcnt: Vec::with_capacity(512),
            intr_refcnt: Vec::with_capacity(1024),
            intr_at_rank: Vec::with_capacity(512),
        }
    }

    // Build 256-bucket prefix table on top 8 bits of q_hashes for ~1-step rank lookup
    fn prepare_q(&mut self, q_hashes: &[u32]) {
        self.q_map.reset_with_sorted(q_hashes);
        self.q_bucket_off.fill(0);
        for &h in q_hashes {
            let b = (h >> 24) as usize;
            self.q_bucket_off[b + 1] += 1;
        }
        for b in 1..=256 {
            self.q_bucket_off[b] += self.q_bucket_off[b - 1];
        }
    }
}

/// Fast single-window bottom-`s` intersection count (used for `peak_pos` seed evaluation).
/// Avoids allocating/populating `win_elems`, `match_refcnt`, `intr_refcnt`, and the sliding loop.
fn eval_l2_single_window(
    q_hashes: &[u32],
    window_mins: &[MinPos],
    sc: &mut MapperScratch,
) -> usize {
    let s = q_hashes.len();
    if window_mins.is_empty() || s == 0 {
        return 0;
    }
    let q_max = q_hashes[s - 1];
    sc.intr_map.clear(window_mins.len());
    sc.match_refcnt.clear();
    sc.match_refcnt.resize(s, 0);
    sc.intr_at_rank.clear();
    sc.intr_at_rank.resize(s + 1, 0);

    let mut num_unique_intr: u32 = 0;
    let q_bucket_off = &sc.q_bucket_off;
    for m in window_mins {
        if m.hash > q_max {
            continue;
        }
        if let Some(qi) = sc.q_map.get(m.hash) {
            unsafe {
                *sc.match_refcnt.get_unchecked_mut(qi as usize) = 1;
            }
        } else {
            let mut is_new = false;
            sc.intr_map.get_or_insert_with(m.hash, || {
                is_new = true;
                let id = num_unique_intr;
                num_unique_intr += 1;
                id
            });
            if is_new {
                let b = (m.hash >> 24) as usize;
                let mut i = q_bucket_off[b] as usize;
                let hi = q_bucket_off[b + 1] as usize;
                while i < hi && unsafe { *q_hashes.get_unchecked(i) } < m.hash {
                    i += 1;
                }
                unsafe {
                    *sc.intr_at_rank.get_unchecked_mut(i) += 1;
                }
            }
        }
    }

    // Walk prefix of Q + intruders until merged count reaches s
    let mut merged = 0usize;
    let mut shared = 0usize;
    for j in 0..s {
        merged += unsafe { *sc.intr_at_rank.get_unchecked(j) } as usize;
        if merged >= s {
            break;
        }
        if unsafe { *sc.match_refcnt.get_unchecked(j) } != 0 {
            shared += 1;
        }
        merged += 1;
        if merged >= s {
            break;
        }
    }
    shared
}

/// Exact O(mlen) sliding-k L2 evaluation over `window_mins` (with ZERO sorting and ZERO trees!).
/// Maintains exact `k` = smallest j in 0..=s with j + I(j) >= s, where I(j) is the number of
/// unique intruders strictly < Q[j], and `cur_shared` = number of unique matches in Q[0..k].
fn sweep_l2_sliding_k(
    q_hashes: &[u32],
    window_mins: &[MinPos],
    x_lo: u32,
    x_hi: u32,
    win_span: u32,
    min_hits: usize,
    sc: &mut MapperScratch,
) -> (usize, u32, u32) {
    let s = q_hashes.len();
    let q_max = q_hashes[s - 1];
    let mlen = window_mins.len();
    if mlen == 0 || s == 0 {
        return (0, x_lo, x_lo);
    }

    // Classify every minimizer in window_mins once in O(mlen)
    sc.intr_map.clear(mlen);
    sc.win_elems.clear();
    sc.win_elems.reserve(mlen);
    let mut num_unique_intr: u32 = 0;

    for m in window_mins {
        if m.hash > q_max {
            sc.win_elems.push(WinElem {
                kind: 0,
                rank: 0,
                slot: 0,
            });
            continue;
        }
        if let Some(q_idx) = sc.q_map.get(m.hash) {
            sc.win_elems.push(WinElem {
                kind: 1,
                rank: 0,
                slot: q_idx,
            });
        } else {
            let q_bucket_off = &sc.q_bucket_off;
            let val = sc.intr_map.get_or_insert_with(m.hash, || {
                let id = num_unique_intr;
                num_unique_intr += 1;
                let b = (m.hash >> 24) as usize;
                let mut i = q_bucket_off[b] as usize;
                let hi = q_bucket_off[b + 1] as usize;
                while i < hi && unsafe { *q_hashes.get_unchecked(i) } < m.hash {
                    i += 1;
                }
                (id << 16) | (i as u32)
            });
            sc.win_elems.push(WinElem {
                kind: 2,
                rank: (val & 0xFFFF) as u16,
                slot: val >> 16,
            });
        }
    }

    // Reset tiny L1-resident counters
    sc.match_refcnt.clear();
    sc.match_refcnt.resize(s, 0);
    sc.intr_at_rank.clear();
    sc.intr_at_rank.resize(s + 1, 0);
    sc.intr_refcnt.clear();
    sc.intr_refcnt.resize(num_unique_intr as usize, 0);

    let mut k_idx: usize = s; // exact number of Q elements in bottom-s (initially 0 intruders => k = s)
    let mut intr_le_k: usize = 0; // I(k_idx) = sum_{r=0..=k_idx} intr_at_rank[r]
    let mut cur_shared: usize = 0; // unique matches in Q[0..k_idx]

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn add_elem(
        e: WinElem,
        s: usize,
        k_idx: &mut usize,
        intr_le_k: &mut usize,
        cur_shared: &mut usize,
        match_refcnt: &mut [u16],
        intr_refcnt: &mut [u16],
        intr_at_rank: &mut [u16],
    ) {
        if e.kind == 1 {
            let qi = e.slot as usize;
            let c = unsafe { match_refcnt.get_unchecked_mut(qi) };
            if *c == 0 && qi < *k_idx {
                *cur_shared += 1;
            }
            *c += 1;
        } else if e.kind == 2 {
            let id = e.slot as usize;
            let c = unsafe { intr_refcnt.get_unchecked_mut(id) };
            *c += 1;
            if *c == 1 {
                let r = e.rank as usize;
                unsafe {
                    *intr_at_rank.get_unchecked_mut(r) += 1;
                }
                if r <= *k_idx {
                    *intr_le_k += 1;
                    while *k_idx > 0 {
                        let new_intr = *intr_le_k - unsafe { *intr_at_rank.get_unchecked(*k_idx) } as usize;
                        if (*k_idx - 1) + new_intr >= s {
                            *intr_le_k = new_intr;
                            *k_idx -= 1;
                            if unsafe { *match_refcnt.get_unchecked(*k_idx) } > 0 {
                                *cur_shared -= 1;
                            }
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn rem_elem(
        e: WinElem,
        s: usize,
        k_idx: &mut usize,
        intr_le_k: &mut usize,
        cur_shared: &mut usize,
        match_refcnt: &mut [u16],
        intr_refcnt: &mut [u16],
        intr_at_rank: &mut [u16],
    ) {
        if e.kind == 1 {
            let qi = e.slot as usize;
            let c = unsafe { match_refcnt.get_unchecked_mut(qi) };
            *c -= 1;
            if *c == 0 && qi < *k_idx {
                *cur_shared -= 1;
            }
        } else if e.kind == 2 {
            let id = e.slot as usize;
            let c = unsafe { intr_refcnt.get_unchecked_mut(id) };
            *c -= 1;
            if *c == 0 {
                let r = e.rank as usize;
                unsafe {
                    *intr_at_rank.get_unchecked_mut(r) -= 1;
                }
                if r <= *k_idx {
                    *intr_le_k -= 1;
                    while *k_idx < s && (*k_idx + *intr_le_k) < s {
                        if unsafe { *match_refcnt.get_unchecked(*k_idx) } > 0 {
                            *cur_shared += 1;
                        }
                        *k_idx += 1;
                        *intr_le_k += unsafe { *intr_at_rank.get_unchecked(*k_idx) } as usize;
                    }
                }
            }
        }
    }

    let mut x = x_lo;
    let mut w_l = 0usize;
    let mut w_r = 0usize;

    while w_r < mlen && window_mins[w_r].pos <= x + win_span {
        add_elem(
            sc.win_elems[w_r],
            s,
            &mut k_idx,
            &mut intr_le_k,
            &mut cur_shared,
            &mut sc.match_refcnt,
            &mut sc.intr_refcnt,
            &mut sc.intr_at_rank,
        );
        w_r += 1;
    }

    let mut best_sh = 0usize;
    let mut tie_first = x_lo;
    let mut tie_last = x_lo;

    loop {
        let next_leave = if w_l < w_r {
            window_mins[w_l].pos.saturating_add(1)
        } else {
            u32::MAX
        };
        let next_enter = if w_r < mlen {
            window_mins[w_r].pos.saturating_sub(win_span)
        } else {
            u32::MAX
        };
        let next_event = next_leave.min(next_enter);
        let seg_end = if next_event == u32::MAX {
            x_hi
        } else {
            next_event.saturating_sub(1).min(x_hi)
        };

        if cur_shared >= min_hits {
            if cur_shared > best_sh {
                best_sh = cur_shared;
                tie_first = x;
                tie_last = seg_end;
            } else if cur_shared == best_sh {
                tie_last = seg_end;
            }
        }

        if next_event == u32::MAX || next_event > x_hi {
            break;
        }
        x = next_event;
        while w_l < w_r && window_mins[w_l].pos < x {
            rem_elem(
                sc.win_elems[w_l],
                s,
                &mut k_idx,
                &mut intr_le_k,
                &mut cur_shared,
                &mut sc.match_refcnt,
                &mut sc.intr_refcnt,
                &mut sc.intr_at_rank,
            );
            w_l += 1;
        }
        while w_r < mlen && window_mins[w_r].pos <= x + win_span {
            add_elem(
                sc.win_elems[w_r],
                s,
                &mut k_idx,
                &mut intr_le_k,
                &mut cur_shared,
                &mut sc.match_refcnt,
                &mut sc.intr_refcnt,
                &mut sc.intr_at_rank,
            );
            w_r += 1;
        }
    }

    (best_sh, tie_first, tie_last)
}

#[allow(clippy::too_many_arguments)]
fn map_fragment(
    frag_idx: u32,
    q_start: u32,
    q_hashes: &[u32],
    ref_index: &RefIndex,
    k: u32,
    frag_len: u32,
    sc: &mut MapperScratch,
    out_hits: &mut Vec<(usize, FragMapping)>,
) {
    let s = q_hashes.len();
    if s == 0 {
        return;
    }
    let min_hits = compute_min_hits(s, k, frag_len);
    if s < min_hits {
        return;
    }

    // Step 1: Collect raw postings & count hits per reference genome
    sc.raw_hits.clear();
    for &g in &sc.touched_genomes {
        sc.genome_counts[g as usize] = 0;
    }
    sc.touched_genomes.clear();

    const PREFETCH_DIST: usize = 8;
    let q_len = q_hashes.len();
    let mut pi = 0usize;
    while pi < PREFETCH_DIST && pi < q_len {
        ref_index.prefetch(unsafe { *q_hashes.get_unchecked(pi) });
        pi += 1;
    }
    for (qi, &h) in q_hashes.iter().enumerate() {
        let pf = qi + PREFETCH_DIST;
        if pf < q_len {
            ref_index.prefetch(unsafe { *q_hashes.get_unchecked(pf) });
        }
        let plist = ref_index.lookup(h);
        for &hit in plist {
            let gid = unsafe { *ref_index.seq_to_genome.get_unchecked(hit.seq_id as usize) };
            let c = unsafe { sc.genome_counts.get_unchecked_mut(gid as usize) };
            if *c == 0 {
                sc.touched_genomes.push(gid);
            }
            *c += 1;
            sc.raw_hits.push(hit);
        }
    }

    if sc.raw_hits.len() < min_hits {
        return;
    }

    // Step 2: Bucket only qualifying genomes (>= min_hits total hits across genome)
    sc.qualifying_genomes.clear();
    let mut total_qual = 0u32;
    for &gid in &sc.touched_genomes {
        let c = sc.genome_counts[gid as usize];
        if (c as usize) >= min_hits {
            sc.qualifying_genomes.push(gid);
            sc.genome_offsets[gid as usize] = total_qual;
            total_qual += c;
        }
    }
    if sc.qualifying_genomes.is_empty() {
        return;
    }

    let mut q_prepared = false;

    sc.bucketed_hits.clear();
    let total_qual_usize = total_qual as usize;
    if sc.bucketed_hits.capacity() < total_qual_usize {
        sc.bucketed_hits.reserve(total_qual_usize);
    }
    unsafe {
        sc.bucketed_hits.set_len(total_qual_usize);
    }
    for &hit in &sc.raw_hits {
        let gid = unsafe { *ref_index.seq_to_genome.get_unchecked(hit.seq_id as usize) } as usize;
        if (sc.genome_counts[gid] as usize) >= min_hits {
            let dst = sc.genome_offsets[gid] as usize;
            unsafe {
                *sc.bucketed_hits.get_unchecked_mut(dst) = hit;
            }
            sc.genome_offsets[gid] += 1;
        }
    }

    let win_span = frag_len - k;

    // Step 3: For each qualifying genome, run L1 sliding window + exact tightened O(mlen) L2
    let mut cursor = 0usize;
    for qi in 0..sc.qualifying_genomes.len() {
        let gid = sc.qualifying_genomes[qi] as usize;
        let cnt = sc.genome_counts[gid] as usize;
        let base_c = cursor;
        cursor += cnt;

        sc.bucketed_hits[base_c..base_c + cnt]
            .sort_unstable_by_key(|h| ((h.seq_id as u64) << 32) | (h.pos as u64));

        // L1 candidate intervals within each contig, tracking hit slice range & peak window
        sc.l1_cands.clear();
        let mut idx = base_c;
        let end_all = base_c + cnt;
        while idx < end_all {
            let sid = sc.bucketed_hits[idx].seq_id;
            let mut end_idx = idx + 1;
            while end_idx < end_all && sc.bucketed_hits[end_idx].seq_id == sid {
                end_idx += 1;
            }
            if end_idx - idx >= min_hits {
                let mut l = idx;
                for r in idx..end_idx {
                    while sc.bucketed_hits[r].pos - sc.bucketed_hits[l].pos > win_span {
                        l += 1;
                    }
                    let wh = (r - l + 1) as u32;
                    if (wh as usize) >= min_hits {
                        if let Some(last) = sc.l1_cands.last_mut() {
                            if last.0 == sid
                                && sc.bucketed_hits[l].pos <= sc.bucketed_hits[last.2 - 1].pos
                            {
                                last.2 = r + 1;
                                if wh > last.4 {
                                    last.4 = wh;
                                    last.3 = sc.bucketed_hits[l].pos;
                                }
                                continue;
                            }
                        }
                        sc.l1_cands.push((sid, l, r + 1, sc.bucketed_hits[l].pos, wh));
                    }
                }
            }
            idx = end_idx;
        }

        if sc.l1_cands.is_empty() {
            continue;
        }

        if !q_prepared {
            sc.prepare_q(q_hashes);
            q_prepared = true;
        }

        // Evaluate strongest L1 candidate first to tighten branch-and-bound across candidates
        if sc.l1_cands.len() > 1 {
            sc.l1_cands.sort_unstable_by(|a, b| b.4.cmp(&a.4));
        }

        let mut best_sh = 0usize;
        let mut best_seq = 0u32;
        let mut tie_first = 0u32;
        let mut tie_last = 0u32;

        for ci in 0..sc.l1_cands.len() {
            let (sid, h_lo, h_hi, peak_pos, max_l1) = sc.l1_cands[ci];
            if (max_l1 as usize) < best_sh {
                break;
            }
            let r_mins = ref_index.contig_minimizers(sid);
            if r_mins.is_empty() {
                continue;
            }
            let clen = ref_index.seq_len[sid as usize];
            let max_rstart = clen.saturating_sub(frag_len);
            let n_cand_hits = h_hi - h_lo;

            // Exact seed evaluation at peak_pos (single window ~240 minimizers!) to tighten
            // [x_lo, x_hi] from ~9,000 bp down to ~3,100–4,200 bp with 100% mathematical exactness!
            let mut floor_hits = best_sh.max(min_hits);
            if n_cand_hits >= 8 && max_l1 >= 8 {
                let p0 = peak_pos.min(max_rstart);
                let lo0 = r_mins.partition_point(|m| m.pos < p0);
                let hi0 = r_mins.partition_point(|m| m.pos <= p0.saturating_add(win_span));
                if hi0 > lo0 {
                    let seed_sh = eval_l2_single_window(q_hashes, &r_mins[lo0..hi0], sc);
                    if seed_sh > floor_hits {
                        floor_hits = seed_sh;
                    }
                }
            }

            // Any window [x, x + win_span] with >= floor_hits matching hits MUST satisfy:
            //   x + win_span >= hits[h_lo + floor_hits - 1].pos   (at least floor_hits hits <= x + win_span)
            //   x <= hits[h_hi - floor_hits].pos                  (at least floor_hits hits >= x)
            if floor_hits > n_cand_hits {
                continue;
            }
            let req_lo_pos = sc.bucketed_hits[h_lo + floor_hits - 1].pos;
            let req_hi_pos = sc.bucketed_hits[h_hi - floor_hits].pos;
            let x_hi = req_hi_pos.min(max_rstart);
            let x_lo = req_lo_pos.saturating_sub(win_span).min(x_hi);
            let search_hi = x_hi.saturating_add(win_span);

            let lo = r_mins.partition_point(|m| m.pos < x_lo);
            let hi = r_mins.partition_point(|m| m.pos <= search_hi);
            if hi <= lo {
                continue;
            }
            let (sh, tf, tl) = sweep_l2_sliding_k(
                q_hashes,
                &r_mins[lo..hi],
                x_lo,
                x_hi,
                win_span,
                floor_hits,
                sc,
            );
            if sh >= min_hits {
                if sh > best_sh {
                    best_sh = sh;
                    best_seq = sid;
                    tie_first = tf;
                    tie_last = tl;
                } else if sh == best_sh && sid == best_seq {
                    tie_first = tie_first.min(tf);
                    tie_last = tie_last.max(tl);
                }
            }
        }

        if best_sh >= min_hits {
            let ani = jaccard_to_ani((best_sh as f64) / (s as f64), k);
            let clen = ref_index.seq_len[best_seq as usize];
            let max_rstart = clen.saturating_sub(frag_len);
            let r_start = (tie_first + (tie_last - tie_first) / 2).min(max_rstart);
            out_hits.push((
                gid,
                FragMapping {
                    frag_idx,
                    q_start,
                    r_seq_id: best_seq,
                    r_start,
                    ani,
                },
            ));
        }
    }
}

/// 1-to-1 reciprocal best-hit filter on the reference side (greedy by descending ANI,
/// rejecting mappings that overlap an already-accepted mapping on the same reference contig
/// by >= 30% of fragLen). Zero per-bin heap allocations using a flat open-addressed bin table
/// and linked node array.
fn reciprocal_filter(mut mappings: Vec<FragMapping>, frag_len: u32) -> Vec<FragMapping> {
    if mappings.len() <= 1 {
        return mappings;
    }
    mappings.sort_unstable_by(|a, b| {
        b.ani
            .total_cmp(&a.ani)
            .then_with(|| a.frag_idx.cmp(&b.frag_idx))
    });

    // Reject if overlap >= 30% of fragLen (i.e. |r1 - r2| < 70% of fragLen)
    let min_sep = ((frag_len as u64 * 7) / 10) as u32;
    let bin_w = min_sep.max(1);
    let n = mappings.len();
    let cap = (n * 4).max(32).next_power_of_two();
    let mask = cap - 1;
    let mut ht_keys = vec![u64::MAX; cap];
    let mut ht_heads = vec![u32::MAX; cap];
    let mut nodes: Vec<(u32, u32)> = Vec::with_capacity(n); // (r_start, next_node)
    let mut accepted: Vec<FragMapping> = Vec::with_capacity(n);

    #[inline(always)]
    fn hash_bin(key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
    }

    for m in mappings {
        let bin = m.r_start / bin_w;
        let mut overlaps = false;
        let b_lo = bin.saturating_sub(1);
        let b_hi = bin + 1;
        'outer: for b in b_lo..=b_hi {
            let key = ((m.r_seq_id as u64) << 32) | (b as u64);
            let mut idx = hash_bin(key) & mask;
            loop {
                let k = unsafe { *ht_keys.get_unchecked(idx) };
                if k == u64::MAX {
                    break;
                }
                if k == key {
                    let mut cur = unsafe { *ht_heads.get_unchecked(idx) };
                    while cur != u32::MAX {
                        let (p, next) = unsafe { *nodes.get_unchecked(cur as usize) };
                        if m.r_start.abs_diff(p) < min_sep {
                            overlaps = true;
                            break 'outer;
                        }
                        cur = next;
                    }
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        if !overlaps {
            let key = ((m.r_seq_id as u64) << 32) | (bin as u64);
            let mut idx = hash_bin(key) & mask;
            loop {
                let k = unsafe { *ht_keys.get_unchecked(idx) };
                if k == u64::MAX {
                    let node_id = nodes.len() as u32;
                    nodes.push((m.r_start, u32::MAX));
                    ht_keys[idx] = key;
                    ht_heads[idx] = node_id;
                    break;
                }
                if k == key {
                    let node_id = nodes.len() as u32;
                    nodes.push((m.r_start, ht_heads[idx]));
                    ht_heads[idx] = node_id;
                    break;
                }
                idx = (idx + 1) & mask;
            }
            accepted.push(m);
        }
    }

    accepted.sort_unstable_by_key(|m| m.frag_idx);
    accepted
}

/// Map all queries against the reference index in parallel with 100% deterministic output.
pub fn map_all_queries(
    queries: &[QuerySketch],
    ref_index: &RefIndex,
    k: u32,
    frag_len: u32,
    min_fraction: f64,
    keep_mappings: bool,
    threads: usize,
) -> Vec<PairResult> {
    let num_queries = queries.len();
    let num_refs = ref_index.num_genomes;

    const CHUNK_SIZE: usize = 32;
    let mut chunks: Vec<(usize, usize, usize)> = Vec::new();
    for (qid, q) in queries.iter().enumerate() {
        let nf = q.frags.len();
        let mut start = 0;
        while start < nf {
            let end = (start + CHUNK_SIZE).min(nf);
            chunks.push((qid, start, end));
            start = end;
        }
    }

    let n_pairs = num_queries * num_refs;
    let next_chunk = AtomicUsize::new(0);
    let worker_count = threads.min(chunks.len()).max(1);

    let mut merged_pairs: Vec<Vec<FragMapping>> = (0..n_pairs).map(|_| Vec::new()).collect();

    if !chunks.is_empty() {
        let worker_results: Vec<Mutex<Vec<Vec<FragMapping>>>> =
            (0..worker_count).map(|_| Mutex::new(Vec::new())).collect();

        std::thread::scope(|s| {
            for wr_slot in &worker_results {
                let chunks_ref = &chunks;
                let next_ref = &next_chunk;
                s.spawn(move || {
                    let mut sc = MapperScratch::new(num_refs);
                    let mut local_hits: Vec<(usize, FragMapping)> = Vec::with_capacity(256);
                    let mut local_pairs: Vec<Vec<FragMapping>> =
                        (0..n_pairs).map(|_| Vec::new()).collect();
                    loop {
                        let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                        if ci >= chunks_ref.len() {
                            break;
                        }
                        let (qid, f_start, f_end) = chunks_ref[ci];
                        let q = &queries[qid];
                        let base = qid * num_refs;
                        local_hits.clear();
                        for fi in f_start..f_end {
                            let meta = q.frags[fi];
                            let hs = meta.hash_start as usize;
                            let he = hs + meta.hash_len as usize;
                            map_fragment(
                                fi as u32,
                                meta.q_start,
                                &q.frag_hashes[hs..he],
                                ref_index,
                                k,
                                frag_len,
                                &mut sc,
                                &mut local_hits,
                            );
                        }
                        for &(rid, m) in &local_hits {
                            local_pairs[base + rid].push(m);
                        }
                    }
                    *wr_slot.lock().unwrap() = local_pairs;
                });
            }
        });

        for wr in worker_results {
            let lp = wr.into_inner().unwrap();
            for (idx, mut v) in lp.into_iter().enumerate() {
                if !v.is_empty() {
                    merged_pairs[idx].append(&mut v);
                }
            }
        }
    }

    let mut all_results = Vec::new();
    for qid in 0..num_queries {
        let q_total = queries[qid].total_frags;
        let mut q_results = Vec::new();
        for rid in 0..num_refs {
            let raw = std::mem::take(&mut merged_pairs[qid * num_refs + rid]);
            if raw.is_empty() {
                continue;
            }
            let kept = reciprocal_filter(raw, frag_len);
            let mapped = kept.len() as u32;
            let r_total = ref_index.genome_total_frags[rid];
            let min_total = q_total.min(r_total);
            if mapped == 0 || min_total == 0 {
                continue;
            }
            if (mapped as f64) < min_fraction * (min_total as f64) {
                continue;
            }
            let sum_ani: f64 = kept.iter().map(|m| m.ani).sum();
            let mean_ani = sum_ani / (mapped as f64);
            q_results.push(PairResult {
                query_id: qid,
                ref_id: rid,
                ani: mean_ani,
                mapped_frags: mapped,
                total_frags: q_total,
                mappings: if keep_mappings { kept } else { Vec::new() },
            });
        }
        q_results.sort_unstable_by(|a, b| {
            b.ani
                .total_cmp(&a.ani)
                .then_with(|| a.ref_id.cmp(&b.ref_id))
        });
        all_results.extend(q_results);
    }

    all_results
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bottom_s_naive(q_hashes: &[u32], r_hashes: &[u32]) -> usize {
        let s = q_hashes.len();
        let mut r_uniq = r_hashes.to_vec();
        r_uniq.sort_unstable();
        r_uniq.dedup();
        let mut i = 0;
        let mut j = 0;
        let mut merged = 0;
        let mut shared = 0;
        while merged < s && i < s && j < r_uniq.len() {
            if q_hashes[i] == r_uniq[j] {
                shared += 1;
                i += 1;
                j += 1;
            } else if q_hashes[i] < r_uniq[j] {
                i += 1;
            } else {
                j += 1;
            }
            merged += 1;
        }
        shared
    }

    #[test]
    fn sliding_k_l2_matches_brute_force_window_sweep() {
        let mut rng: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        let mut sc = MapperScratch::new(1);
        for trial in 0..80 {
            let s = 3 + (trial % 25);
            let mut q: Vec<u32> = (0..s).map(|_| next_u32()).collect();
            q.sort_unstable();
            q.dedup();
            if q.is_empty() {
                continue;
            }
            sc.prepare_q(&q);

            let mlen = 10 + (trial * 3) % 50;
            let mut r_mins: Vec<MinPos> = Vec::with_capacity(mlen);
            let mut pos = 5u32;
            for idx in 0..mlen {
                pos += 1 + (next_u32() % 15);
                let h = if idx % 4 == 0 {
                    q[(next_u32() as usize) % q.len()]
                } else if idx % 7 == 0 && !r_mins.is_empty() {
                    r_mins[idx / 2].hash // duplicate intruder or match!
                } else {
                    next_u32()
                };
                r_mins.push(MinPos { hash: h, pos });
            }

            let win_span = 40u32;
            let x_lo = 0u32;
            let x_hi = pos;
            let (fast_sh, fast_tf, fast_tl) =
                sweep_l2_sliding_k(&q, &r_mins, x_lo, x_hi, win_span, 1, &mut sc);

            // Brute-force check every integer x in x_lo..=x_hi
            let mut bf_sh = 0usize;
            let mut bf_tf = x_lo;
            let mut bf_tl = x_lo;
            for x in x_lo..=x_hi {
                let slice: Vec<u32> = r_mins
                    .iter()
                    .filter(|m| m.pos >= x && m.pos <= x + win_span)
                    .map(|m| m.hash)
                    .collect();
                let sh = bottom_s_naive(&q, &slice);
                if sh >= 1 {
                    if sh > bf_sh {
                        bf_sh = sh;
                        bf_tf = x;
                        bf_tl = x;
                    } else if sh == bf_sh {
                        bf_tl = x;
                    }
                }
            }

            assert_eq!(fast_sh, bf_sh, "best_sh mismatch on trial {}", trial);
            if bf_sh > 0 {
                assert_eq!(fast_tf, bf_tf, "tie_first mismatch on trial {}", trial);
                assert_eq!(fast_tl, bf_tl, "tie_last mismatch on trial {}", trial);
            }
        }
    }
}
