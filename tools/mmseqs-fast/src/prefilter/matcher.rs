//! Per-query matching: port of `QueryMatcher`, `CacheFriendlyOperations` and
//! `UngappedAlignment` (MMseqs2 18-8cc5c), including their tie-breaking and quirks.

use super::index::Entry;
use super::kmer::{kmer_index, KmerGen};
use super::PrefilterIndex;
use crate::matrix::{ALPH, X};

#[derive(Clone, Copy, Default, Debug)]
pub struct Cr {
    pub id: u32,
    pub diag: u16,
    pub count: u8,
}

/// Hit before sorting/conversion: internal target id, score, diagonal.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub id: u32,
    pub score: i32,
    pub diag: u16,
}

const LONG: usize = 32768;
const DIAG_BIN: usize = 8;

pub struct Workspace<'a> {
    idx: &'a PrefilterIndex,
    gen: KmerGen<'a>,
    bias: Vec<f32>,
    profile: Vec<i8>,
    qlen: usize,
    hits: Vec<Entry>,
    ptr: Vec<usize>,
    found: Vec<Cr>,
    tmp: Vec<Cr>,
    bins: Vec<Vec<Cr>>,
    bin_tmp: Vec<(u32, u16)>,
    dup: Vec<u8>,
    score_sizes: [u32; 256],
    diag_cnt: Vec<u8>,
    diag_match: Vec<u32>,
    pub out: Vec<Hit>,
}

impl<'a> Workspace<'a> {
    pub fn new(idx: &'a PrefilterIndex) -> Workspace<'a> {
        let nb = idx.bin_count;
        Workspace {
            idx,
            gen: KmerGen::new(idx.k, &idx.three, &idx.two),
            bias: Vec::new(),
            profile: Vec::new(),
            qlen: 0,
            hits: Vec::new(),
            ptr: Vec::new(),
            found: Vec::new(),
            tmp: Vec::new(),
            bins: (0..nb).map(|_| Vec::new()).collect(),
            bin_tmp: Vec::new(),
            dup: vec![0u8; (idx.n_targets >> idx.bin_bits) + 1],
            score_sizes: [0; 256],
            diag_cnt: if idx.diag_score { vec![0u8; 65536] } else { Vec::new() },
            diag_match: if idx.diag_score { vec![0u32; 65536 * DIAG_BIN] } else { Vec::new() },
            out: Vec::new(),
        }
    }

    #[inline]
    fn h(&self, id: u32) -> usize {
        (id >> self.idx.bin_bits) as usize
    }

    // ---------------- CacheFriendlyOperations ----------------

    fn hash_elements(&mut self, input: &[Cr]) {
        let mask = self.idx.bin_count as u32 - 1;
        for b in self.bins.iter_mut() {
            b.clear();
        }
        for &e in input {
            self.bins[(e.id & mask) as usize].push(e);
        }
    }

    /// `findDuplicates` over query positions `from..=to`; appends to `self.found`.
    fn find_duplicates(&mut self, from: usize, to: usize, output_size: usize, total_score: bool) -> usize {
        let mask = self.idx.bin_count as u32 - 1;
        for b in self.bins.iter_mut() {
            b.clear();
        }
        for i in from..=to {
            for e in &self.hits[self.ptr[i]..self.ptr[i + 1]] {
                let seq = e.seq;
                let pos = e.pos;
                self.bins[(seq & mask) as usize].push(Cr { id: seq, diag: (i as u16).wrapping_sub(pos), count: 0 });
            }
        }
        self.dup.iter_mut().for_each(|d| *d = 0);
        let mut produced = 0usize;
        let bins = std::mem::take(&mut self.bins);
        for bin in bins.iter() {
            self.bin_tmp.clear();
            for e in bin {
                let h = self.h(e.id);
                let cur = e.diag as u8;
                if cur == self.dup[h] {
                    self.bin_tmp.push((e.id, e.diag));
                }
                self.dup[h] = cur;
            }
            if produced + self.bin_tmp.len().min(bin.len() / 2) >= output_size {
                self.bins = bins;
                return produced;
            }
            if total_score {
                for &(id, _) in &self.bin_tmp {
                    let h = self.h(id);
                    self.dup[h] = 0;
                }
                for &(id, _) in &self.bin_tmp {
                    let h = self.h(id);
                    if self.dup[h] < 255 {
                        self.dup[h] += 1;
                    }
                }
                for &(id, diag) in &self.bin_tmp {
                    let h = self.h(id);
                    if self.dup[h] != 0 {
                        self.found.push(Cr { id, diag, count: self.dup[h] });
                        produced += 1;
                    }
                    self.dup[h] = 0;
                }
            } else {
                for &(id, diag) in self.bin_tmp.iter().rev() {
                    let h = self.h(id);
                    self.dup[h] = (diag as u8).wrapping_add(1);
                }
                for &(id, diag) in &self.bin_tmp {
                    let h = self.h(id);
                    if self.dup[h] != diag as u8 {
                        self.found.push(Cr { id, diag, count: 0 });
                        produced += 1;
                    }
                    self.dup[h] = diag as u8;
                }
            }
            for e in bin {
                let h = self.h(e.id);
                self.dup[h] = 0;
            }
        }
        self.bins = bins;
        produced
    }

    /// `mergeElementsByScore` on `self.found` (in place).
    fn merge_by_score(&mut self) {
        let input = std::mem::take(&mut self.found);
        self.hash_elements(&input);
        let mut out = input;
        out.clear();
        let bins = std::mem::take(&mut self.bins);
        for bin in bins.iter() {
            for e in bin {
                let h = self.h(e.id);
                let d = self.dup[h];
                self.dup[h] = if e.count > 0xFF - d { 0xFF } else { d + e.count };
            }
            for e in bin {
                let h = self.h(e.id);
                if self.dup[h] != 0 {
                    out.push(Cr { id: e.id, diag: e.diag, count: self.dup[h] });
                }
                self.dup[h] = e.diag as u8;
            }
        }
        self.bins = bins;
        self.found = out;
    }

    /// `mergeElementsByDiagonal` on `self.found` (in place).
    fn merge_by_diagonal(&mut self, keep_scored: bool) {
        let input = std::mem::take(&mut self.found);
        self.hash_elements(&input);
        let mut out = input;
        out.clear();
        let bins = std::mem::take(&mut self.bins);
        for bin in bins.iter() {
            if keep_scored {
                for e in bin {
                    let h = self.h(e.id);
                    self.dup[h] = (e.diag as u8).wrapping_add(1);
                }
                for e in bin.iter().rev() {
                    let h = self.h(e.id);
                    if e.count != 0 || self.dup[h] != e.diag as u8 {
                        out.push(*e);
                    }
                    self.dup[h] = e.diag as u8;
                }
            } else {
                for e in bin.iter().rev() {
                    let h = self.h(e.id);
                    self.dup[h] = (e.diag as u8).wrapping_add(1);
                }
                for e in bin {
                    let h = self.h(e.id);
                    if self.dup[h] != e.diag as u8 {
                        out.push(*e);
                    }
                    self.dup[h] = e.diag as u8;
                }
            }
        }
        self.bins = bins;
        self.found = out;
    }

    /// `keepMaxScoreElementOnly` on `self.found` (in place).
    fn keep_max(&mut self) {
        let input = std::mem::take(&mut self.found);
        self.hash_elements(&input);
        let mut out = input;
        out.clear();
        self.dup.iter_mut().for_each(|d| *d = 0);
        let bins = std::mem::take(&mut self.bins);
        for bin in bins.iter() {
            for e in bin {
                let h = self.h(e.id);
                if e.count > self.dup[h] {
                    self.dup[h] = e.count;
                }
            }
            for e in bin {
                let h = self.h(e.id);
                if self.dup[h] == e.count {
                    out.push(*e);
                    self.dup[h] = 0;
                }
            }
        }
        self.bins = bins;
        self.found = out;
    }

    // ---------------- UngappedAlignment ----------------

    fn create_profile(&mut self, q: &[u8]) {
        self.qlen = q.len();
        self.profile.clear();
        self.profile.resize(q.len() * ALPH, 0);
        let m = &self.idx.ungapped_mat;
        for pos in 0..q.len() {
            let b = self.bias[pos];
            let v = if b < 0.0 { (b / 4.0) as f64 - 0.5 } else { (b / 4.0) as f64 + 0.5 };
            let corr = (v as f32) as i8;
            let row = &m.sub[q[pos] as usize];
            for i in 0..ALPH {
                self.profile[pos * ALPH + i] = (row[i] as i32 + corr as i32) as i8;
            }
        }
    }

    #[inline]
    fn scalar(&self, prof_off: usize, len: usize, t: &[u8]) -> i32 {
        let prof = &self.profile[prof_off * ALPH..];
        let mut max = 0i32;
        let mut score = 0i32;
        for pos in 0..len {
            score += prof[pos * ALPH + t[pos] as usize] as i32;
            if score < 0 {
                score = 0;
            }
            if score > max {
                max = score;
            }
        }
        max
    }

    fn single(&self, t: &[u8], diagonal: i32, min_dist: u32) -> i32 {
        let qlen = self.qlen as u32;
        let tlen = t.len() as u32;
        if diagonal >= 0 && min_dist < qlen {
            let l = tlen.min(qlen - min_dist);
            self.scalar(min_dist as usize, l as usize, t)
        } else if diagonal < 0 && min_dist < tlen {
            let l = (tlen - min_dist).min(qlen);
            self.scalar(0, l as usize, &t[min_dist as usize..])
        } else {
            0
        }
    }

    fn long_score(&self, t: &[u8], diag: u16) -> i32 {
        let mut total = 0;
        for dv in 1..=(1 + t.len() / 32768) as i64 {
            let real = (-dv * 65536 + diag as i64) as i32;
            total = total.max(self.single(t, real, real.unsigned_abs()));
        }
        for dv in 0..=(self.qlen / 65536) as i64 {
            let real = (dv * 65536 + diag as i64) as i32;
            total = total.max(self.single(t, real, real.unsigned_abs()));
        }
        total
    }

    #[inline]
    fn dist_from_diag(d: u16) -> u16 {
        (0u16.wrapping_sub(d)).min(d)
    }

    fn score_cr(&self, id: u32, diag: u16) -> i32 {
        let t = self.idx.lookup.get(id as usize);
        if self.qlen >= LONG || t.len() >= LONG {
            self.long_score(t, diag)
        } else {
            self.single(t, diag as i16 as i32, Self::dist_from_diag(diag) as u32)
        }
    }

    fn score_group(&mut self, diag: u16, n: usize) {
        let base = diag as usize * DIAG_BIN;
        let lookup = &self.idx.lookup;
        if self.qlen >= LONG {
            for k in 0..n {
                let fi = self.diag_match[base + k] as usize;
                let t = lookup.get(self.found[fi].id as usize);
                self.found[fi].count = self.long_score(t, diag).min(255) as u8;
            }
            return;
        }
        let sdiag = diag as i16 as i32;
        let min_dist = Self::dist_from_diag(diag) as u32;
        if n == DIAG_BIN {
            let mut lanes = [(0usize, 0usize); DIAG_BIN];
            for k in 0..DIAG_BIN {
                let fi = self.diag_match[base + k] as usize;
                let len = lookup.get(self.found[fi].id as usize).len();
                lanes[k] = (if len >= LONG { 0 } else { len }, k);
            }
            lanes.sort_by_key(|l| l.0); // stable, as libstdc++ insertion sort on 8 elements
            for slot in 0..DIAG_BIN {
                let (len, k) = lanes[slot];
                let fk = self.diag_match[base + k] as usize;
                let score = if len == 0 { 0 } else { self.single(lookup.get(self.found[fk].id as usize), sdiag, min_dist) };
                self.found[fk].count = score.min(255) as u8;
                if len == 0 {
                    // upstream reads hits[slot] (unsorted) here
                    let fs = self.diag_match[base + slot] as usize;
                    let t = lookup.get(self.found[fs].id as usize);
                    if t.len() >= LONG {
                        self.found[fk].count = self.long_score(t, diag).min(255) as u8;
                    }
                }
            }
        } else {
            for k in 0..n {
                let fi = self.diag_match[base + k] as usize;
                let t = lookup.get(self.found[fi].id as usize);
                let s = if t.len() >= LONG { self.long_score(t, diag) } else { self.single(t, sdiag, min_dist) };
                self.found[fi].count = s.min(255) as u8;
            }
        }
    }

    /// `UngappedAlignment::align` over all of `self.found`.
    fn align(&mut self) {
        for i in 0..self.found.len() {
            if self.found[i].count != 0 {
                continue;
            }
            let d = self.found[i].diag as usize;
            let c = self.diag_cnt[d] as usize;
            self.diag_match[d * DIAG_BIN + c] = i as u32;
            self.diag_cnt[d] += 1;
            if c + 1 == DIAG_BIN {
                self.score_group(d as u16, DIAG_BIN);
                self.diag_cnt[d] = 0;
            }
        }
        for d in 0..65536usize {
            let c = self.diag_cnt[d] as usize;
            if c > 0 {
                self.score_group(d as u16, c);
            }
            self.diag_cnt[d] = 0;
        }
    }

    // ---------------- QueryMatcher ----------------

    /// `QueryMatcher::match`; leaves candidates in `self.found` and returns their count.
    fn do_match(&mut self, q: &[u8]) -> usize {
        let idx = self.idx;
        let span = idx.span;
        let diag_scoring = idx.diag_score;
        let max_db_matches = idx.max_db_matches;
        let found_size = idx.found_size;
        self.hits.clear();
        self.found.clear();
        self.ptr.clear();
        self.ptr.resize(q.len() + 2, 0);
        let mut num_matches = 0usize;
        let mut overflow_hit_count = 0usize;
        let mut index_start = 0usize;
        let mut index_to = 0usize;
        let mut kmer = [0u8; 8];
        let nk = idx.pat.len();
        if q.len() >= span {
            'outer: for i in 0..=q.len() - span {
                let mut bc = 0f32;
                let mut has_x = false;
                for (d, &p) in idx.pat.iter().enumerate() {
                    bc += self.bias[i + p];
                    kmer[d] = q[i + p];
                    has_x |= kmer[d] == X;
                }
                if has_x {
                    index_to = i;
                    self.ptr[i] = self.hits.len();
                    continue;
                }
                let bias = (if bc < 0.0 { bc as f64 - 0.5 } else { bc as f64 + 0.5 }) as i16;
                let thr = (idx.kmer_thr - bias as i32).max(0) as i16;
                let exact;
                let list: &[usize] = if idx.exact {
                    exact = [kmer_index(&kmer[..nk])];
                    &exact
                } else {
                    self.gen.generate(&kmer[..nk], thr);
                    &[]
                };
                let nlist = if idx.exact { 1 } else { self.gen.out.len() };
                self.ptr[i] = self.hits.len();
                for kp in 0..nlist {
                    let km = if idx.exact { list[0] } else { self.gen.out[kp] };
                    let entries = idx.table.list(km);
                    let s = entries.len();
                    if self.hits.len() + s >= max_db_matches {
                        self.ptr[i + 1] = self.hits.len();
                        self.found.truncate(overflow_hit_count);
                        let hit_count = self.find_duplicates(index_start, i, found_size - overflow_hit_count, !diag_scoring);
                        self.found.truncate(overflow_hit_count + hit_count);
                        if overflow_hit_count != 0 {
                            if diag_scoring {
                                self.merge_by_diagonal(true);
                                self.align();
                                self.keep_max();
                            } else {
                                self.merge_by_score();
                            }
                            overflow_hit_count = self.found.len();
                        } else {
                            overflow_hit_count = hit_count;
                        }
                        self.hits.clear();
                        self.ptr[i] = 0;
                        index_start = i;
                        num_matches = 0;
                        if s >= max_db_matches {
                            break 'outer;
                        }
                    }
                    self.hits.extend_from_slice(entries);
                    num_matches += s;
                }
                index_to = i;
            }
        }
        self.ptr[index_to + 1] = num_matches;
        self.found.truncate(overflow_hit_count);
        let mut hit_count = 0;
        if num_matches > 0 {
            hit_count = self.find_duplicates(index_start, index_to, found_size - overflow_hit_count, !diag_scoring);
            self.found.truncate(overflow_hit_count + hit_count);
            if overflow_hit_count != 0 {
                if diag_scoring {
                    self.merge_by_diagonal(false);
                } else {
                    self.merge_by_score();
                }
                hit_count = self.found.len();
            }
        }
        self.found.truncate(hit_count);
        if !diag_scoring {
            for e in &self.found {
                self.score_sizes[e.count as usize] += 1;
            }
        }
        hit_count
    }

    fn score_threshold(&self, max_hits: usize) -> u32 {
        let mut found = 0usize;
        let mut thr = 255u32;
        while thr > 0 {
            found += self.score_sizes[thr as usize] as usize;
            if found >= max_hits {
                break;
            }
            thr -= 1;
        }
        thr
    }

    /// Stable bucket sort by descending count, keeping counts >= thr (`radixSortByScoreSize`).
    fn radix(list: &[Cr], thr: u32, out: &mut Vec<Cr>) {
        out.clear();
        out.extend(list.iter().filter(|e| e.count as u32 >= thr));
        out.sort_by(|a, b| b.count.cmp(&a.count));
    }

    /// `QueryMatcher::matchQuery`; results (internal ids) in `self.out`.
    pub fn match_query(&mut self, q: &[u8], identity: Option<u32>) {
        let idx = self.idx;
        self.score_sizes = [0; 256];
        if idx.comp_bias_corr {
            idx.kmer_mat.local_bias_correction(q, &mut self.bias, idx.comp_bias_corr_scale);
        } else {
            self.bias.clear();
            self.bias.resize(q.len(), 0.0);
        }
        if idx.diag_score {
            self.create_profile(q);
        }
        let result_size = self.do_match(q);
        debug_assert_eq!(result_size, self.found.len());
        let max_hits = idx.max_hits;
        let min_thr = idx.min_diag_thr;
        self.out.clear();
        if let Some(id) = identity {
            self.out.push(Hit { id, score: if idx.diag_score { 65535 } else { 255 }, diag: 0 });
        }
        let mut sorted = std::mem::take(&mut self.tmp);
        if idx.diag_score {
            self.align();
            self.keep_max();
            self.score_sizes = [0; 256];
            for e in &self.found {
                self.score_sizes[e.count as usize] += 1;
            }
            let thr = self.score_threshold(max_hits).max(min_thr);
            if self.found.len() < idx.found_size / 2 {
                Self::radix(&self.found, thr, &mut sorted);
                if thr >= 255 {
                    let (n, max_self) = self.rescore(q, &mut sorted);
                    let mut s2 = Vec::with_capacity(n);
                    Self::radix(&sorted[..n], 0, &mut s2);
                    self.get_result(&s2, identity, 0, max_self);
                } else {
                    self.get_result(&sorted, identity, thr, 0);
                }
            } else {
                sorted.clear();
                sorted.extend(self.found.iter().filter(|e| e.count as u32 >= thr));
                sorted.sort_by(|a, b| b.count.cmp(&a.count));
                self.get_result(&sorted, identity, thr, 0);
            }
        } else {
            let thr = self.score_threshold(max_hits).max(min_thr);
            Self::radix(&self.found, thr, &mut sorted);
            self.get_result(&sorted, identity, thr, 0);
        }
        self.tmp = sorted;
        let start = if identity.is_some() { 1 } else { 0 };
        if self.out.len() > 1 {
            self.out[start..].sort_by(|a, b| b.score.abs().cmp(&a.score.abs()).then(a.id.cmp(&b.id)));
        }
    }

    fn rescore(&self, q: &[u8], list: &mut [Cr]) -> (usize, i32) {
        let self_score = if self.qlen >= LONG { self.long_score(q, 0) } else { self.single(q, 0, 0) };
        let max_self = (self_score - 255).max(1).min(65535);
        let flt = max_self as f32;
        let mut n = 0;
        while n < list.len() && list[n].count as u32 >= 255 {
            let ns = (self.score_cr(list[n].id, list[n].diag) as u32).wrapping_sub(255);
            let s = ns.min(65535) as f32;
            list[n].count = (((s / flt) * 255.0f32) as f64 + 0.5) as i32 as u8;
            n += 1;
        }
        (n, max_self)
    }

    fn get_result(&mut self, list: &[Cr], identity: Option<u32>, thr: u32, rescale: i32) {
        let max_hits = self.idx.max_hits;
        let qid = identity.unwrap_or(u32::MAX);
        for e in list {
            if self.out.len() >= max_hits {
                break;
            }
            if (e.count as u32) < thr || e.id == qid {
                continue;
            }
            let mut score = e.count as i32;
            if self.idx.diag_score {
                if rescale != 0 {
                    score = (255u32 + (e.count as u32 * rescale as u32) / 255) as i32;
                } else if e.count >= 255 {
                    score = self.score_cr(e.id, e.diag);
                }
            }
            self.out.push(Hit { id: e.id, score, diag: e.diag });
        }
    }
}
