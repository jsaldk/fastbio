//! Per-query matching: port of `QueryMatcher`, `CacheFriendlyOperations` and
//! `UngappedAlignment` (MMseqs2 18-8cc5c), including their tie-breaking and quirks.
//!
//! Optimized with:
//! - Direct `KmerGen -> bins` scatter (eliminates `self.hits` copy and `k == 6` Vec churn)
//! - `touched_diags` sparse flush (eliminates 65,536-entry scan per query)
//! - AVX2 8-way simultaneous diagonal scoring (`csrc/diag_avx2.c`)

use super::kmer::{kmer_index, KmerGen};
use super::PrefilterIndex;
use crate::matrix::{ALPH, X};
use std::sync::OnceLock;

extern "C" {
    #[cfg_attr(feature = "asm-diag", link_name = "mmsf_diag_single_asm")]
    fn mmsf_diag_single_avx2(prof: *const i8, t: *const u8, len: i32) -> i32;
    #[cfg_attr(feature = "asm-diag", link_name = "mmsf_diag_batch8_asm")]
    fn mmsf_diag_batch8_avx2(prof: *const i8, ptrs: *const *const u8, lens: *const i32, out: *mut u8);
}

fn has_avx2() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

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
const MAX_KMER_RESULT_SIZE: usize = 262144 * 32;

pub struct Workspace<'a> {
    idx: &'a PrefilterIndex,
    gen: KmerGen<'a>,
    avx2: bool,
    bias: Vec<f32>,
    profile: Vec<i8>,
    qlen: usize,
    found: Vec<Cr>,
    tmp: Vec<Cr>,
    bins: Vec<Vec<Cr>>,
    bin_tmp: Vec<(u32, u16)>,
    dup: Vec<u8>,
    score_sizes: [u32; 256],
    diag_cnt: Vec<u8>,
    diag_match: Vec<u32>,
    touched_diags: Vec<u16>,
    s0_buf: Vec<i16>,
    i0_buf: Vec<u16>,
    s1_buf: Vec<i16>,
    i1_buf: Vec<u16>,
    pub out: Vec<Hit>,
}

impl<'a> Workspace<'a> {
    pub fn new(idx: &'a PrefilterIndex) -> Workspace<'a> {
        let nb = idx.bin_count;
        Workspace {
            idx,
            gen: KmerGen::new(idx.k, &idx.three, &idx.two),
            avx2: has_avx2(),
            bias: Vec::new(),
            profile: Vec::new(),
            qlen: 0,
            found: Vec::new(),
            tmp: Vec::new(),
            bins: (0..nb).map(|_| Vec::new()).collect(),
            bin_tmp: Vec::new(),
            dup: vec![0u8; (idx.n_targets >> idx.bin_bits) + 1],
            score_sizes: [0; 256],
            diag_cnt: if idx.diag_score { vec![0u8; 65536] } else { Vec::new() },
            diag_match: if idx.diag_score { vec![0u32; 65536 * DIAG_BIN] } else { Vec::new() },
            touched_diags: Vec::with_capacity(256),
            s0_buf: Vec::new(),
            i0_buf: Vec::new(),
            s1_buf: Vec::new(),
            i1_buf: Vec::new(),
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

    /// `findDuplicates` directly on already-populated `self.bins`; appends to `self.found`.
    fn find_duplicates_from_bins(&mut self, output_size: usize, total_score: bool) -> usize {
        self.dup.fill(0);
        let mut produced = 0usize;
        let bins = std::mem::take(&mut self.bins);
        let bin_bits = self.idx.bin_bits;
        for bin in bins.iter() {
            if bin.is_empty() {
                continue;
            }
            self.bin_tmp.clear();
            for e in bin {
                let h = (e.id >> bin_bits) as usize;
                let cur = e.diag as u8;
                // SAFETY: h <= (n_targets >> bin_bits) < dup.len().
                let slot = unsafe { self.dup.get_unchecked_mut(h) };
                if cur == *slot {
                    self.bin_tmp.push((e.id, e.diag));
                }
                *slot = cur;
            }
            if produced + self.bin_tmp.len().min(bin.len() / 2) >= output_size {
                self.bins = bins;
                return produced;
            }
            if !self.bin_tmp.is_empty() {
                if total_score {
                    for &(id, _) in &self.bin_tmp {
                        unsafe { *self.dup.get_unchecked_mut((id >> bin_bits) as usize) = 0 };
                    }
                    for &(id, _) in &self.bin_tmp {
                        let slot = unsafe { self.dup.get_unchecked_mut((id >> bin_bits) as usize) };
                        *slot = slot.saturating_add(1);
                    }
                    for &(id, diag) in &self.bin_tmp {
                        let slot = unsafe { self.dup.get_unchecked_mut((id >> bin_bits) as usize) };
                        if *slot != 0 {
                            self.found.push(Cr { id, diag, count: *slot });
                            produced += 1;
                        }
                        *slot = 0;
                    }
                } else {
                    for &(id, diag) in self.bin_tmp.iter().rev() {
                        unsafe { *self.dup.get_unchecked_mut((id >> bin_bits) as usize) = (diag as u8).wrapping_add(1) };
                    }
                    for &(id, diag) in &self.bin_tmp {
                        let slot = unsafe { self.dup.get_unchecked_mut((id >> bin_bits) as usize) };
                        if *slot != diag as u8 {
                            self.found.push(Cr { id, diag, count: 0 });
                            produced += 1;
                        }
                        *slot = diag as u8;
                    }
                }
            }
            for e in bin {
                unsafe { *self.dup.get_unchecked_mut((e.id >> bin_bits) as usize) = 0 };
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
        self.dup.fill(0);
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
        for (pos, &qb) in q.iter().enumerate() {
            let b = self.bias[pos];
            let v = if b < 0.0 { (b / 4.0) as f64 - 0.5 } else { (b / 4.0) as f64 + 0.5 };
            let corr = (v as f32) as i8;
            let row = &m.sub[qb as usize];
            let dst = &mut self.profile[pos * ALPH..(pos + 1) * ALPH];
            for i in 0..ALPH {
                dst[i] = (row[i] as i32 + corr as i32) as i8;
            }
        }
    }

    #[inline]
    fn scalar(&self, prof_off: usize, len: usize, t: &[u8]) -> i32 {
        if self.avx2 && len > 0 {
            return unsafe { mmsf_diag_single_avx2(self.profile.as_ptr().add(prof_off * ALPH), t.as_ptr(), len as i32) };
        }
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
            for (k, lane) in lanes.iter_mut().enumerate() {
                let fi = self.diag_match[base + k] as usize;
                let len = lookup.get(self.found[fi].id as usize).len();
                *lane = (if len >= LONG { 0 } else { len }, k);
            }
            lanes.sort_by_key(|l| l.0);
            if self.avx2 {
                let qlen = self.qlen as u32;
                let mut ptrs = [std::ptr::null::<u8>(); DIAG_BIN];
                let mut lens = [0i32; DIAG_BIN];
                let prof_off = if sdiag >= 0 { min_dist as usize } else { 0 };
                let valid_diag = sdiag < 0 || min_dist < qlen;
                if valid_diag {
                    for slot in 0..DIAG_BIN {
                        let (tlen_z, k) = lanes[slot];
                        if tlen_z == 0 {
                            continue;
                        }
                        let fk = self.diag_match[base + k] as usize;
                        let t = lookup.get(self.found[fk].id as usize);
                        let tlen = t.len() as u32;
                        if sdiag >= 0 {
                            ptrs[slot] = t.as_ptr();
                            lens[slot] = tlen.min(qlen - min_dist) as i32;
                        } else if min_dist < tlen {
                            ptrs[slot] = unsafe { t.as_ptr().add(min_dist as usize) };
                            lens[slot] = (tlen - min_dist).min(qlen) as i32;
                        }
                    }
                    let mut out = [0u8; DIAG_BIN];
                    unsafe {
                        mmsf_diag_batch8_avx2(
                            self.profile.as_ptr().add(prof_off * ALPH),
                            ptrs.as_ptr(),
                            lens.as_ptr(),
                            out.as_mut_ptr(),
                        );
                    }
                    for slot in 0..DIAG_BIN {
                        let (len, k) = lanes[slot];
                        let fk = self.diag_match[base + k] as usize;
                        self.found[fk].count = out[slot];
                        if len == 0 {
                            let fs = self.diag_match[base + slot] as usize;
                            let t = lookup.get(self.found[fs].id as usize);
                            if t.len() >= LONG {
                                self.found[fk].count = self.long_score(t, diag).min(255) as u8;
                            }
                        }
                    }
                    return;
                }
            }
            for (slot, &(len, k)) in lanes.iter().enumerate() {
                let fk = self.diag_match[base + k] as usize;
                let score = if len == 0 { 0 } else { self.single(lookup.get(self.found[fk].id as usize), sdiag, min_dist) };
                self.found[fk].count = score.min(255) as u8;
                if len == 0 {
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

    /// `UngappedAlignment::align` over all of `self.found` using sparse `touched_diags`.
    fn align(&mut self) {
        self.touched_diags.clear();
        for i in 0..self.found.len() {
            if self.found[i].count != 0 {
                continue;
            }
            let d = self.found[i].diag as usize;
            let c = self.diag_cnt[d] as usize;
            if c == 0 {
                self.touched_diags.push(d as u16);
            }
            self.diag_match[d * DIAG_BIN + c] = i as u32;
            self.diag_cnt[d] = (c + 1) as u8;
            if c + 1 == DIAG_BIN {
                self.score_group(d as u16, DIAG_BIN);
                self.diag_cnt[d] = 0;
            }
        }
        let n_touched = self.touched_diags.len();
        for ti in 0..n_touched {
            let d = self.touched_diags[ti] as usize;
            let c = self.diag_cnt[d] as usize;
            if c > 0 {
                self.score_group(d as u16, c);
                self.diag_cnt[d] = 0;
            }
        }
    }

    // ---------------- QueryMatcher ----------------

    /// Flush `self.bins` on buffer overflow (`num_matches + s >= max_db_matches`).
    fn flush_overflow(&mut self, overflow_hit_count: &mut usize) {
        let diag_scoring = self.idx.diag_score;
        let found_size = self.idx.found_size;
        self.found.truncate(*overflow_hit_count);
        let hit_count = self.find_duplicates_from_bins(found_size - *overflow_hit_count, !diag_scoring);
        self.found.truncate(*overflow_hit_count + hit_count);
        if *overflow_hit_count != 0 {
            if diag_scoring {
                self.merge_by_diagonal(true);
                self.align();
                self.keep_max();
            } else {
                self.merge_by_score();
            }
            *overflow_hit_count = self.found.len();
        } else {
            *overflow_hit_count = hit_count;
        }
        for b in self.bins.iter_mut() {
            b.clear();
        }
    }

    #[inline]
    fn scatter_kmer(&mut self, km: usize, i_u16: u16, num_matches: &mut usize, overflow_hit_count: &mut usize) -> bool {
        let entries = self.idx.table.list(km);
        let s = entries.len();
        if s == 0 {
            return true;
        }
        let max_db_matches = self.idx.max_db_matches;
        if *num_matches + s >= max_db_matches {
            self.flush_overflow(overflow_hit_count);
            *num_matches = 0;
            if s >= max_db_matches {
                return false;
            }
        }
        let mask = self.idx.bin_count as u32 - 1;
        for e in entries {
            let seq = e.seq;
            let pos = e.pos;
            unsafe {
                self.bins.get_unchecked_mut((seq & mask) as usize).push(Cr {
                    id: seq,
                    diag: i_u16.wrapping_sub(pos),
                    count: 0,
                });
            }
        }
        *num_matches += s;
        true
    }

    #[inline]
    fn scatter_kmer_batch(&mut self, kms: &[u32], i_u16: u16, num_matches: &mut usize, overflow_hit_count: &mut usize) -> bool {
        let offsets = &self.idx.table.offsets;
        let nonempty = &self.idx.table.nonempty;
        let entries_all = &self.idx.table.entries;
        let n = kms.len();
        let mut hits_km = [0u32; 32];
        let mut nh = 0usize;
        if !nonempty.is_empty() {
            for &km in &kms[..n] {
                let km_u = km as usize;
                let word = unsafe { *nonempty.get_unchecked(km_u >> 6) };
                if (word >> (km_u & 63)) & 1 != 0 {
                    hits_km[nh] = km;
                    nh += 1;
                }
            }
            if nh == 0 {
                return true;
            }
        } else {
            hits_km[..n].copy_from_slice(&kms[..n]);
            nh = n;
        }
        // Software-prefetch offsets 8 ahead to overlap DRAM misses (MLP on 256 MB offsets table).
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let p_lim = nh.min(8);
            for m in 0..p_lim {
                std::arch::x86_64::_mm_prefetch(offsets.as_ptr().add(*hits_km.get_unchecked(m) as usize) as *const i8, std::arch::x86_64::_MM_HINT_T0);
            }
        }
        let mut spans: [(u32, u32); 32] = [(0, 0); 32];
        let mut n_nonempty = 0usize;
        for m in 0..nh {
            #[cfg(target_arch = "x86_64")]
            if m + 8 < nh {
                unsafe {
                    std::arch::x86_64::_mm_prefetch(offsets.as_ptr().add(*hits_km.get_unchecked(m + 8) as usize) as *const i8, std::arch::x86_64::_MM_HINT_T0);
                }
            }
            let km = unsafe { *hits_km.get_unchecked(m) } as usize;
            let a = unsafe { *offsets.get_unchecked(km) };
            let b = unsafe { *offsets.get_unchecked(km + 1) };
            if b > a {
                spans[n_nonempty] = (a, b);
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    std::arch::x86_64::_mm_prefetch(entries_all.as_ptr().add(a as usize) as *const i8, std::arch::x86_64::_MM_HINT_T0);
                }
                n_nonempty += 1;
            }
        }
        let max_db_matches = self.idx.max_db_matches;
        let mask = self.idx.bin_count as u32 - 1;
        for &(a, b) in &spans[..n_nonempty] {
            let s = (b - a) as usize;
            if *num_matches + s >= max_db_matches {
                self.flush_overflow(overflow_hit_count);
                *num_matches = 0;
                if s >= max_db_matches {
                    return false;
                }
            }
            let entries = unsafe { entries_all.get_unchecked(a as usize..b as usize) };
            for e in entries {
                let seq = e.seq;
                let pos = e.pos;
                unsafe {
                    self.bins.get_unchecked_mut((seq & mask) as usize).push(Cr {
                        id: seq,
                        diag: i_u16.wrapping_sub(pos),
                        count: 0,
                    });
                }
            }
            *num_matches += s;
        }
        true
    }

    /// `QueryMatcher::match`; leaves candidates in `self.found` and returns their count.
    fn do_match(&mut self, q: &[u8]) -> usize {
        let idx = self.idx;
        let span = idx.span;
        let diag_scoring = idx.diag_score;
        let found_size = idx.found_size;
        self.found.clear();
        for b in self.bins.iter_mut() {
            b.clear();
        }
        let mut num_matches = 0usize;
        let mut overflow_hit_count = 0usize;
        let mut kmer = [0u8; 8];
        let nk = idx.pat.len();
        let fast_k6 = !idx.exact && nk == 6;

        if q.len() >= span {
            let mut kbatch = [0u32; 32];
            'outer: for i in 0..=q.len() - span {
                let mut bc = 0f32;
                let mut has_x = false;
                for (d, &p) in idx.pat.iter().enumerate() {
                    bc += self.bias[i + p];
                    kmer[d] = q[i + p];
                    has_x |= kmer[d] == X;
                }
                if has_x {
                    continue;
                }
                let bias = (if bc < 0.0 { bc as f64 - 0.5 } else { bc as f64 + 0.5 }) as i16;
                let thr = (idx.kmer_thr - bias as i32).max(0) as i16;
                let i_u16 = i as u16;
                if idx.exact {
                    let km = kmer_index(&kmer[..nk]);
                    if !self.scatter_kmer(km, i_u16, &mut num_matches, &mut overflow_hit_count) {
                        break 'outer;
                    }
                } else if fast_k6 {
                    // Direct 3+3 similar-kmer generation -> 32-way prefetched bin scatter.
                    let k0 = kmer[0] as usize + 20 * (kmer[1] as usize + 20 * kmer[2] as usize);
                    let k1 = kmer[3] as usize + 20 * (kmer[4] as usize + 20 * kmer[5] as usize);
                    let s0_max = idx.three.highest(k0);
                    let s1_max = idx.three.highest(k1);
                    let cutoff1 = thr.wrapping_sub(s1_max);
                    let cutoff2_min = (thr as i32 - s0_max as i32) as i16;
                    let mut s0_buf = std::mem::take(&mut self.s0_buf);
                    let mut i0_buf = std::mem::take(&mut self.i0_buf);
                    let mut s1_buf = std::mem::take(&mut self.s1_buf);
                    let mut i1_buf = std::mem::take(&mut self.i1_buf);
                    let (s0, i0) = idx.three.row_for_cutoff(k0, cutoff1, &mut s0_buf, &mut i0_buf);
                    let (s1, i1) = idx.three.row_for_cutoff(k1, cutoff2_min, &mut s1_buf, &mut i1_buf);
                    let mut gen_cnt = 0usize;
                    let mut nb = 0usize;
                    let mut overflowed = false;
                    'k6: for p in 0..s0.len() {
                        let sp = s0[p];
                        if sp < cutoff1 {
                            break;
                        }
                        let cutoff2 = (thr as i32 - sp as i32) as i16;
                        let ki = i0[p] as u32;
                        for j in 0..s1.len() {
                            if gen_cnt + 1 >= MAX_KMER_RESULT_SIZE || s1[j] < cutoff2 {
                                break;
                            }
                            gen_cnt += 1;
                            kbatch[nb] = ki + (i1[j] as u32) * 8000;
                            nb += 1;
                            if nb == 32 {
                                if !self.scatter_kmer_batch(&kbatch[..32], i_u16, &mut num_matches, &mut overflow_hit_count) {
                                    overflowed = true;
                                    break 'k6;
                                }
                                nb = 0;
                            }
                        }
                        if gen_cnt + 1 >= MAX_KMER_RESULT_SIZE {
                            break;
                        }
                    }
                    if !overflowed && nb > 0 && !self.scatter_kmer_batch(&kbatch[..nb], i_u16, &mut num_matches, &mut overflow_hit_count) {
                        overflowed = true;
                    }
                    self.s0_buf = s0_buf;
                    self.i0_buf = i0_buf;
                    self.s1_buf = s1_buf;
                    self.i1_buf = i1_buf;
                    if overflowed {
                        break 'outer;
                    }
                } else {
                    self.gen.generate(&kmer[..nk], thr);
                    let nlist = self.gen.out.len();
                    for kp in 0..nlist {
                        let km = self.gen.out[kp];
                        if !self.scatter_kmer(km, i_u16, &mut num_matches, &mut overflow_hit_count) {
                            break 'outer;
                        }
                    }
                }
            }
        }
        self.found.truncate(overflow_hit_count);
        let mut hit_count = 0;
        if num_matches > 0 {
            hit_count = self.find_duplicates_from_bins(found_size - overflow_hit_count, !diag_scoring);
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
        let max_self = (self_score - 255).clamp(1, 65535);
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
                } else if e.count == 255 {
                    score = self.score_cr(e.id, e.diag);
                }
            }
            self.out.push(Hit { id: e.id, score, diag: e.diag });
        }
    }
}

#[cfg(all(test, feature = "asm-diag"))]
mod asm_diag_tests {
    use super::*;

    fn reference(p: &[i8], t: &[u8]) -> i32 {
        let (mut sum, mut best) = (0, 0);
        for (row, &code) in p.chunks_exact(21).zip(t) {
            sum = (sum + i32::from(row[code as usize])).max(0);
            best = best.max(sum);
        }
        best
    }

    fn check(profile: &[i8], lanes: &[Vec<u8>; 8]) {
        assert_eq!(ALPH, 21);
        let mut ptrs = [std::ptr::null(); 8];
        let mut lens = [0; 8];
        let mut expected = [0; 8];
        for (k, t) in lanes.iter().enumerate() {
            assert!(t.len() * ALPH <= profile.len() && t.iter().all(|&x| x < 21));
            if !t.is_empty() {
                ptrs[k] = t.as_ptr();
            }
            lens[k] = i32::try_from(t.len()).unwrap();
            let score = reference(profile, t);
            // SAFETY: the profile and each nonempty lane satisfy the checked extents above.
            let got = unsafe { mmsf_diag_single_avx2(profile.as_ptr(), ptrs[k], lens[k]) };
            assert_eq!(got, score, "lane {k}");
            expected[k] = score.min(255) as u8;
        }
        if has_avx2() {
            let mut out = [0xa5; 10];
            // SAFETY: eight validated lanes, eight bytes of writable space, and CPUID checked.
            unsafe {
                mmsf_diag_batch8_avx2(profile.as_ptr(), ptrs.as_ptr(), lens.as_ptr(), out[1..].as_mut_ptr());
            }
            assert_eq!(&out[1..9], &expected, "lengths {lens:?}");
            assert_eq!((out[0], out[9]), (0xa5, 0xa5));
        }
    }

    #[test]
    fn transpose_boundaries_and_variable_tails() {
        let mut seed = 0x92b0_e841u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for n in (0..=96).chain([127, 128, 129, 511, 4097, 32767]) {
            for spread in [0, 1, 7] {
                let profile: Vec<i8> = (0..(n + 7 * spread) * ALPH)
                    .map(|_| (next() % 15) as i8 - 8)
                    .collect();
                let lanes = std::array::from_fn(|k| {
                    (0..n + k * spread).map(|_| next() % 21).collect()
                });
                check(&profile, &lanes);
            }
        }
    }

    #[test]
    fn signed_extremes_saturation_and_null_pointers() {
        for v in [i8::MIN, 0, 1, i8::MAX] {
            for n in [0, 1, 7, 8, 9, 254, 255, 256, 4096] {
                let lanes = std::array::from_fn(|i| vec![[0, 4, 5, 14, 15, 16, 19, 20][i]; n]);
                check(&vec![v; n * ALPH], &lanes);
            }
        }
    }
}
