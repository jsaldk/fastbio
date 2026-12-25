use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::config::Config;
use crate::contaminant::ContaminantFinder;
use crate::math::{
    binomial_survival, detect_phred_encoding, duplication_corrected_count, gc_truncated_len,
    make_base_groups, normal_pdf, BaseGroup, GcModel, PhredEncoding,
};
use crate::simd;

pub const OVERREP_CUTOFF: usize = 8000;
const OVERREP_SLOTS: usize = 16384; // power of 2 >= 2 * 8000
const OVERREP_MASK: usize = OVERREP_SLOTS - 1;
const QUAL_FLUSH_INTERVAL: u32 = 60_000;

/// Fast 64-bit word-at-a-time uppercase-masked hash (8x fewer ops than byte FNV-1a).
/// Treats ASCII lowercase letters identically to uppercase (matching FastQC `toUpperCase`).
#[inline(always)]
fn hash_seq_upper(seq: &[u8]) -> u64 {
    let n = if seq.len() > 75 { 50 } else { seq.len() };
    let ptr = seq.as_ptr();
    let mut h: u64 = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut i = 0usize;
    while i + 8 <= n {
        let w = unsafe { (ptr.add(i) as *const u64).read_unaligned() }.to_le() & 0xDFDF_DFDF_DFDF_DFDF;
        h = (h ^ w).wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(27);
        i += 8;
    }
    if i < n {
        let mut tail = 0u64;
        for j in i..n {
            tail |= ((unsafe { *ptr.add(j) } & 0xDF) as u64) << ((j - i) * 8);
        }
        h = (h ^ tail).wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(27);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h
}

#[inline(always)]
fn eq_upper(key_upper: &[u8], raw_seq: &[u8]) -> bool {
    let n = if raw_seq.len() > 75 { 50 } else { raw_seq.len() };
    if key_upper.len() != n {
        return false;
    }
    let kp = key_upper.as_ptr();
    let rp = raw_seq.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let kw = unsafe { (kp.add(i) as *const u64).read_unaligned() };
        let rw = unsafe { (rp.add(i) as *const u64).read_unaligned() };
        if kw != rw {
            for j in i..i + 8 {
                let b = unsafe { *rp.add(j) };
                let u = if b.is_ascii_lowercase() { b - 32 } else { b };
                if unsafe { *kp.add(j) } != u {
                    return false;
                }
            }
        }
        i += 8;
    }
    while i < n {
        let b = unsafe { *rp.add(i) };
        let u = if b.is_ascii_lowercase() { b - 32 } else { b };
        if unsafe { *kp.add(i) } != u {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(always)]
fn make_upper_key(seq: &[u8]) -> Box<[u8]> {
    let n = if seq.len() > 75 { 50 } else { seq.len() };
    let mut v = Vec::with_capacity(n);
    for &b in &seq[..n] {
        v.push(if b.is_ascii_lowercase() { b - 32 } else { b });
    }
    v.into_boxed_slice()
}

/// Immutable 16-bit-tagged open-addressed hash table of the first 8,000 unique sequences.
/// `slots` is 64 KB (fits in L1/L2 cache); misses NEVER touch `keys`.
pub struct FrozenOverRepSet {
    pub keys: Vec<Box<[u8]>>,
    /// Packed `(tag16 << 16) | (id + 1)`, 0 = empty.
    slots: Vec<u32>,
}

impl FrozenOverRepSet {
    #[inline(always)]
    pub fn lookup(&self, raw_seq: &[u8]) -> Option<usize> {
        let h = hash_seq_upper(raw_seq);
        let tag = ((h >> 48) as u32) << 16;
        let mut idx = (h as usize) & OVERREP_MASK;
        loop {
            let entry = unsafe { *self.slots.get_unchecked(idx) };
            if entry == 0 {
                return None;
            }
            if (entry & 0xFFFF_0000) == tag {
                let id = ((entry & 0xFFFF) - 1) as usize;
                if eq_upper(unsafe { self.keys.get_unchecked(id) }, raw_seq) {
                    return Some(id);
                }
            }
            idx = (idx + 1) & OVERREP_MASK;
        }
    }
}

/// Phase-A builder for `OverRepresentedSeqs` (exact first 8,000 unique sequences).
pub struct OverRepBuilder {
    pub keys: Vec<Box<[u8]>>,
    pub counts: Vec<u64>,
    slots: Vec<u32>, // packed (tag16 << 16) | (id + 1)
    pub total_count: u64,
    pub count_at_unique_limit: u64,
    pub frozen: bool,
}

impl OverRepBuilder {
    pub fn new() -> Self {
        Self {
            keys: Vec::with_capacity(OVERREP_CUTOFF),
            counts: Vec::with_capacity(OVERREP_CUTOFF),
            slots: vec![0u32; OVERREP_SLOTS],
            total_count: 0,
            count_at_unique_limit: 0,
            frozen: false,
        }
    }

    #[inline]
    pub fn observe(&mut self, seq: &[u8]) {
        self.total_count += 1;
        let h = hash_seq_upper(seq);
        let tag = ((h >> 48) as u32) << 16;
        let mut idx = (h as usize) & OVERREP_MASK;
        loop {
            let entry = self.slots[idx];
            if entry == 0 {
                if !self.frozen {
                    let id = self.keys.len();
                    self.keys.push(make_upper_key(seq));
                    self.counts.push(1);
                    self.slots[idx] = tag | ((id + 1) as u32);
                    self.count_at_unique_limit = self.total_count;
                    if self.keys.len() == OVERREP_CUTOFF {
                        self.frozen = true;
                    }
                }
                return;
            }
            if (entry & 0xFFFF_0000) == tag {
                let id = ((entry & 0xFFFF) - 1) as usize;
                if eq_upper(&self.keys[id], seq) {
                    self.counts[id] += 1;
                    return;
                }
            }
            idx = (idx + 1) & OVERREP_MASK;
        }
    }

    pub fn freeze(&self) -> Arc<FrozenOverRepSet> {
        Arc::new(FrozenOverRepSet {
            keys: self.keys.clone(),
            slots: self.slots.clone(),
        })
    }
}

/// Extract tile ID from Illumina read header using exact FastQC v0.11.2 rule.
#[inline]
pub fn detect_tile_split_pos(header: &[u8]) -> Option<usize> {
    let mut colons = 0usize;
    for &b in header {
        if b == b':' {
            colons += 1;
        }
    }
    let parts = colons + 1;
    let pos = if parts >= 7 {
        4
    } else if parts >= 5 {
        2
    } else {
        return None;
    };
    parse_tile_at(header, pos).map(|_| pos)
}

#[inline]
pub fn parse_tile_at(header: &[u8], split_pos: usize) -> Option<i32> {
    let mut field = 0usize;
    let mut start = 0usize;
    let len = header.len();
    for i in 0..=len {
        if i == len || header[i] == b':' {
            if field == split_pos {
                let slice = &header[start..i];
                if slice.is_empty() {
                    return None;
                }
                let mut neg = false;
                let mut idx = 0;
                if slice[0] == b'-' {
                    neg = true;
                    idx = 1;
                } else if slice[0] == b'+' {
                    idx = 1;
                }
                if idx >= slice.len() {
                    return None;
                }
                let mut val: i32 = 0;
                for &c in &slice[idx..] {
                    if !c.is_ascii_digit() {
                        return None;
                    }
                    val = val.checked_mul(10)?.checked_add((c - b'0') as i32)?;
                }
                return Some(if neg { -val } else { val });
            }
            field += 1;
            start = i + 1;
        }
    }
    None
}

/// Per-worker / per-file accumulator. Compact L1/L2 cache footprint, zero inner-loop heap allocations.
pub struct WorkerStats {
    pub total_sequences: u64,
    pub filtered_sequences: u64,
    pub min_len: usize,
    pub max_len: usize,
    pub min_qual_char: u8,
    pub max_qual_char: u8,
    pub is_colorspace: bool,

    // Per-base ACGTN counts (SIMD u8 vertical accumulator flushed every 255 reads)
    acc_a: Vec<u8>,
    acc_c: Vec<u8>,
    acc_g: Vec<u8>,
    acc_t: Vec<u8>,
    acc_n: Vec<u8>,
    acc_batch: u8,
    pub pos_a: Vec<u64>,
    pub pos_c: Vec<u64>,
    pub pos_g: Vec<u64>,
    pub pos_t: Vec<u64>,
    pub pos_n: Vec<u64>,

    // L1-resident per-base quality histogram: transposed [ascii_q * stride + pos] in u16, flushed every 60k reads
    pub qual_hist_u16: Vec<u16>,
    pub qual_hist_stride: usize,
    qual_batch: u32,
    pub qual_hist_u64: Vec<u64>,
    pub qual_hist_u64_stride: usize,
    pub max_qual_len: usize,

    // Per-sequence average quality score counts (integer sum / len, ASCII 0..127)
    pub seq_qual_counts: [u64; 128],

    // Sequence length counts
    pub length_counts: Vec<u64>,

    // Per-sequence GC counts by truncated length
    pub gc_small: Vec<Vec<u64>>, // trunc_len <= 200
    pub gc_large: HashMap<usize, Vec<u64>>,

    // Adapter start counts: adapter_starts[adapter_idx][pos] = #reads whose FIRST hit is at pos
    pub adapter_starts: Vec<Vec<u64>>,
    pub max_adapter_seq_len: usize,
    longest_adapter: usize,
    is_default_adapters: bool,
    adapter_seqs: Vec<Vec<u8>>,

    // Per-tile quality counts (sampled 1 in 10 unfiltered reads; u32 halves RSS vs u64)
    pub tile_counts: HashMap<i32, Vec<[u32; 128]>>,
    pub tile_disabled: bool,
    pub tile_split_pos: i32, // -2 = unset, -1 = disabled, >=0 = colon field index
    pub tile_max_len: usize,

    // Kmer samples (sampled 1 in 50 unfiltered reads, truncated to 500bp; flat buffer avoids heap churn)
    pub kmer_size: usize,
    pub kmer_ranges: Vec<(u64, u32, u32)>,
    pub kmer_bytes: Vec<u8>,

    // OverRep local counts (used when FrozenOverRepSet is active)
    pub overrep_counts: Vec<u64>,

    skip_tile: bool,
    skip_adapter: bool,
    skip_kmer: bool,
    skip_overrep: bool,
}

impl WorkerStats {
    pub fn new(cfg: &Config, tile_split_pos: i32, has_frozen_overrep: bool) -> Self {
        let k = cfg.kmer_size;
        let longest_adapter = cfg
            .adapters
            .iter()
            .map(|a| a.seq.len())
            .max()
            .unwrap_or(0);
        let skip_adapter = cfg.limits.is_ignored("adapter") || cfg.adapters.is_empty();
        let skip_tile = cfg.limits.is_ignored("tile");
        let skip_kmer = cfg.limits.is_ignored("kmer");
        let skip_overrep =
            cfg.limits.is_ignored("overrepresented") && cfg.limits.is_ignored("duplication");

        Self {
            total_sequences: 0,
            filtered_sequences: 0,
            min_len: usize::MAX,
            max_len: 0,
            min_qual_char: 126,
            max_qual_char: 0,
            is_colorspace: false,

            acc_a: Vec::new(),
            acc_c: Vec::new(),
            acc_g: Vec::new(),
            acc_t: Vec::new(),
            acc_n: Vec::new(),
            acc_batch: 0,
            pos_a: Vec::new(),
            pos_c: Vec::new(),
            pos_g: Vec::new(),
            pos_t: Vec::new(),
            pos_n: Vec::new(),

            qual_hist_u16: Vec::new(),
            qual_hist_stride: 0,
            qual_batch: 0,
            qual_hist_u64: Vec::new(),
            qual_hist_u64_stride: 0,
            max_qual_len: 0,

            seq_qual_counts: [0u64; 128],
            length_counts: Vec::new(),

            gc_small: Vec::new(),
            gc_large: HashMap::new(),

            adapter_starts: vec![Vec::new(); cfg.adapters.len()],
            max_adapter_seq_len: 0,
            longest_adapter,
            is_default_adapters: cfg.is_default_adapters && cfg.adapters.len() == 3,
            adapter_seqs: cfg.adapters.iter().map(|a| a.seq.clone()).collect(),

            tile_counts: HashMap::new(),
            tile_disabled: tile_split_pos == -1 || skip_tile,
            tile_split_pos,
            tile_max_len: 0,

            kmer_size: k,
            kmer_ranges: Vec::new(),
            kmer_bytes: Vec::new(),

            overrep_counts: if has_frozen_overrep && !skip_overrep {
                vec![0u64; OVERREP_CUTOFF]
            } else {
                Vec::new()
            },

            skip_tile,
            skip_adapter,
            skip_kmer,
            skip_overrep,
        }
    }

    #[inline]
    fn ensure_seq_len(&mut self, len: usize) {
        if len > self.pos_a.len() {
            self.acc_a.resize(len, 0);
            self.acc_c.resize(len, 0);
            self.acc_g.resize(len, 0);
            self.acc_t.resize(len, 0);
            self.acc_n.resize(len, 0);
            self.pos_a.resize(len, 0);
            self.pos_c.resize(len, 0);
            self.pos_g.resize(len, 0);
            self.pos_t.resize(len, 0);
            self.pos_n.resize(len, 0);
        }
        if len >= self.length_counts.len() {
            self.length_counts.resize(len + 2, 0);
        }
    }

    #[inline]
    fn ensure_qual_len(&mut self, qlen: usize) {
        if qlen > self.max_qual_len {
            self.max_qual_len = qlen;
            if qlen > self.qual_hist_stride {
                let new_stride = qlen.next_multiple_of(64).max(256);
                let mut new_buf = vec![0u16; 128 * new_stride];
                let old_stride = self.qual_hist_stride;
                if old_stride > 0 {
                    for q in 0..128 {
                        new_buf[q * new_stride..q * new_stride + old_stride]
                            .copy_from_slice(&self.qual_hist_u16[q * old_stride..(q + 1) * old_stride]);
                    }
                }
                self.qual_hist_u16 = new_buf;
                self.qual_hist_stride = new_stride;
            }
        }
    }

    #[inline]
    pub fn flush_u8_accumulators(&mut self) {
        if self.acc_batch == 0 {
            return;
        }
        simd::flush_u8_to_u64(&mut self.acc_a, &mut self.pos_a);
        simd::flush_u8_to_u64(&mut self.acc_c, &mut self.pos_c);
        simd::flush_u8_to_u64(&mut self.acc_g, &mut self.pos_g);
        simd::flush_u8_to_u64(&mut self.acc_t, &mut self.pos_t);
        simd::flush_u8_to_u64(&mut self.acc_n, &mut self.pos_n);
        self.acc_batch = 0;
    }

    pub fn flush_qual_u16_to_u64(&mut self) {
        if self.qual_batch == 0 || self.qual_hist_u16.is_empty() {
            return;
        }
        let s16 = self.qual_hist_stride;
        if s16 > self.qual_hist_u64_stride {
            let mut new_buf = vec![0u64; 128 * s16];
            let old_s = self.qual_hist_u64_stride;
            if old_s > 0 {
                for q in 0..128 {
                    new_buf[q * s16..q * s16 + old_s]
                        .copy_from_slice(&self.qual_hist_u64[q * old_s..(q + 1) * old_s]);
                }
            }
            self.qual_hist_u64 = new_buf;
            self.qual_hist_u64_stride = s16;
        }
        let s64 = self.qual_hist_u64_stride;
        let copy_len = self.max_qual_len.min(s16);
        for q in 0..128 {
            let src_row = &mut self.qual_hist_u16[q * s16..q * s16 + copy_len];
            let dst_row = &mut self.qual_hist_u64[q * s64..q * s64 + copy_len];
            for (d, s) in dst_row.iter_mut().zip(src_row.iter_mut()) {
                if *s != 0 {
                    *d += *s as u64;
                    *s = 0;
                }
            }
        }
        self.qual_batch = 0;
    }

    /// Process a single unfiltered sequence.
    #[inline]
    pub fn process_read(
        &mut self,
        header: &[u8],
        seq: &[u8],
        qual: &[u8],
        global_idx_1based: u64,
        overrep_builder: Option<&mut OverRepBuilder>,
        frozen_overrep: Option<&FrozenOverRepSet>,
    ) {
        self.total_sequences += 1;
        let slen = seq.len();
        if slen < self.min_len {
            self.min_len = slen;
        }
        if slen > self.max_len {
            self.max_len = slen;
        }
        self.ensure_seq_len(slen);
        self.length_counts[slen] += 1;

        // 1. SIMD per-base ACGTN accumulation + truncated GC count
        let gc_tlen = gc_truncated_len(slen);
        if slen > 0 {
            let gc_cnt = simd::accum_seq_u8(
                seq,
                gc_tlen,
                &mut self.acc_a,
                &mut self.acc_c,
                &mut self.acc_g,
                &mut self.acc_t,
                &mut self.acc_n,
            ) as usize;
            self.acc_batch += 1;
            if self.acc_batch == 255 {
                self.flush_u8_accumulators();
            }
            if gc_tlen > 0 {
                if gc_tlen <= 200 {
                    if self.gc_small.len() <= gc_tlen {
                        self.gc_small.resize_with(gc_tlen + 1, Vec::new);
                    }
                    let hist = &mut self.gc_small[gc_tlen];
                    if hist.is_empty() {
                        hist.resize(gc_tlen + 1, 0);
                    }
                    hist[gc_cnt] += 1;
                } else {
                    let hist = self
                        .gc_large
                        .entry(gc_tlen)
                        .or_insert_with(|| vec![0u64; gc_tlen + 1]);
                    hist[gc_cnt] += 1;
                }
            }
        }

        // 2. SIMD quality scan (min, max, sum, L1-resident transposed [q][pos] u16 histogram)
        let qlen = qual.len();
        if qlen > 0 {
            self.ensure_qual_len(qlen);
            let (mn, mx, sum) =
                simd::scan_qual(qual, &mut self.qual_hist_u16, self.qual_hist_stride);
            self.qual_batch += 1;
            if self.qual_batch == QUAL_FLUSH_INTERVAL {
                self.flush_qual_u16_to_u64();
            }
            if mn < self.min_qual_char {
                self.min_qual_char = mn;
            }
            if mx > self.max_qual_char {
                self.max_qual_char = mx;
            }
            let avg = (sum / qlen as u64) as usize;
            if avg < 128 {
                self.seq_qual_counts[avg] += 1;
            }
        }

        // 3. Per-tile sequence quality (exact 1-in-10 unfiltered sampling)
        if !self.skip_tile && !self.tile_disabled && global_idx_1based.is_multiple_of(10) {
            self.process_tile(header, qual);
        }

        // 4. Adapter content (SIMD fused scan + O(1) start position mark)
        if !self.skip_adapter && slen > self.longest_adapter {
            let eff_len = slen - self.longest_adapter;
            if eff_len > self.max_adapter_seq_len {
                self.max_adapter_seq_len = eff_len;
                for arr in &mut self.adapter_starts {
                    if arr.len() < eff_len {
                        arr.resize(eff_len, 0);
                    }
                }
            }
            if self.is_default_adapters {
                let hits = simd::scan_default_adapters(seq);
                for (a_idx, &p) in hits.iter().enumerate() {
                    if p >= 0 && (p as usize) < self.max_adapter_seq_len {
                        self.adapter_starts[a_idx][p as usize] += 1;
                    }
                }
            } else {
                for a_idx in 0..self.adapter_seqs.len() {
                    let p = simd::find_adapter(seq, &self.adapter_seqs[a_idx]);
                    if p >= 0 && (p as usize) < self.max_adapter_seq_len {
                        self.adapter_starts[a_idx][p as usize] += 1;
                    }
                }
            }
        }

        // 5. Overrepresented sequences + Duplication levels (lock-free 64 KB L1/L2 probe in Phase B)
        if !self.skip_overrep {
            if let Some(builder) = overrep_builder {
                builder.observe(seq);
            } else if let Some(frozen) = frozen_overrep {
                if let Some(id) = frozen.lookup(seq) {
                    self.overrep_counts[id] += 1;
                }
            }
        }

        // 6. Kmer content (exact 1-in-50 unfiltered sampling, truncated to 500bp)
        if !self.skip_kmer && global_idx_1based.is_multiple_of(50) {
            let trunc = slen.min(500);
            let off = self.kmer_bytes.len() as u32;
            self.kmer_bytes.extend_from_slice(&seq[..trunc]);
            self.kmer_ranges.push((global_idx_1based, off, trunc as u32));
        }
    }

    #[inline]
    fn process_tile(&mut self, header: &[u8], qual: &[u8]) {
        if self.tile_split_pos == -2 {
            match detect_tile_split_pos(header) {
                Some(pos) => self.tile_split_pos = pos as i32,
                None => {
                    self.tile_disabled = true;
                    self.tile_split_pos = -1;
                    return;
                }
            }
        }
        let tile = match parse_tile_at(header, self.tile_split_pos as usize) {
            Some(t) => t,
            None => {
                self.tile_disabled = true;
                return;
            }
        };
        let qlen = qual.len();
        if qlen > self.tile_max_len {
            self.tile_max_len = qlen;
            for v in self.tile_counts.values_mut() {
                if v.len() < qlen {
                    v.resize(qlen, [0u32; 128]);
                }
            }
        }
        let cur_len = self.tile_max_len;
        let entry = self
            .tile_counts
            .entry(tile)
            .or_insert_with(|| vec![[0u32; 128]; cur_len]);
        if entry.len() < cur_len {
            entry.resize(cur_len, [0u32; 128]);
        }
        for (i, &q) in qual.iter().enumerate() {
            entry[i][(q & 0x7F) as usize] += 1;
        }
    }

    pub fn finalize_local(&mut self) {
        self.flush_u8_accumulators();
        self.flush_qual_u16_to_u64();
    }

    pub fn merge_from(&mut self, mut other: WorkerStats) {
        other.finalize_local();
        self.finalize_local();

        self.total_sequences += other.total_sequences;
        self.filtered_sequences += other.filtered_sequences;
        if other.min_len < self.min_len {
            self.min_len = other.min_len;
        }
        if other.max_len > self.max_len {
            self.max_len = other.max_len;
        }
        if other.min_qual_char < self.min_qual_char {
            self.min_qual_char = other.min_qual_char;
        }
        if other.max_qual_char > self.max_qual_char {
            self.max_qual_char = other.max_qual_char;
        }
        self.is_colorspace |= other.is_colorspace;

        // Per-base ACGTN
        let n = other.pos_a.len();
        if n > self.pos_a.len() {
            self.pos_a.resize(n, 0);
            self.pos_c.resize(n, 0);
            self.pos_g.resize(n, 0);
            self.pos_t.resize(n, 0);
            self.pos_n.resize(n, 0);
        }
        for i in 0..n {
            self.pos_a[i] += other.pos_a[i];
            self.pos_c[i] += other.pos_c[i];
            self.pos_g[i] += other.pos_g[i];
            self.pos_t[i] += other.pos_t[i];
            self.pos_n[i] += other.pos_n[i];
        }

        // Per-base quality hist (transposed [q * stride + pos])
        if other.max_qual_len > self.max_qual_len {
            self.max_qual_len = other.max_qual_len;
        }
        let target_s = self.qual_hist_u64_stride.max(other.qual_hist_u64_stride);
        if target_s > self.qual_hist_u64_stride {
            let mut new_buf = vec![0u64; 128 * target_s];
            let old_s = self.qual_hist_u64_stride;
            if old_s > 0 {
                for q in 0..128 {
                    new_buf[q * target_s..q * target_s + old_s]
                        .copy_from_slice(&self.qual_hist_u64[q * old_s..(q + 1) * old_s]);
                }
            }
            self.qual_hist_u64 = new_buf;
            self.qual_hist_u64_stride = target_s;
        }
        let os = other.qual_hist_u64_stride;
        if os > 0 {
            let copy_len = other.max_qual_len.min(os);
            let ds = self.qual_hist_u64_stride;
            for q in 0..128 {
                let srow = &other.qual_hist_u64[q * os..q * os + copy_len];
                let drow = &mut self.qual_hist_u64[q * ds..q * ds + copy_len];
                for (d, &s) in drow.iter_mut().zip(srow.iter()) {
                    *d += s;
                }
            }
        }

        // Per-seq quality
        for i in 0..128 {
            self.seq_qual_counts[i] += other.seq_qual_counts[i];
        }

        // Lengths
        if other.length_counts.len() > self.length_counts.len() {
            self.length_counts.resize(other.length_counts.len(), 0);
        }
        for (i, &c) in other.length_counts.iter().enumerate() {
            self.length_counts[i] += c;
        }

        // GC histograms
        if other.gc_small.len() > self.gc_small.len() {
            self.gc_small.resize_with(other.gc_small.len(), Vec::new);
        }
        for (tlen, ovec) in other.gc_small.into_iter().enumerate() {
            if !ovec.is_empty() {
                let dvec = &mut self.gc_small[tlen];
                if dvec.is_empty() {
                    *dvec = ovec;
                } else {
                    for (d, s) in dvec.iter_mut().zip(ovec.iter()) {
                        *d += *s;
                    }
                }
            }
        }
        for (tlen, ovec) in other.gc_large {
            let entry = self
                .gc_large
                .entry(tlen)
                .or_insert_with(|| vec![0u64; tlen + 1]);
            for (d, s) in entry.iter_mut().zip(ovec.iter()) {
                *d += *s;
            }
        }

        // Adapters
        if other.max_adapter_seq_len > self.max_adapter_seq_len {
            self.max_adapter_seq_len = other.max_adapter_seq_len;
        }
        for (a_idx, oarr) in other.adapter_starts.into_iter().enumerate() {
            let darr = &mut self.adapter_starts[a_idx];
            if oarr.len() > darr.len() {
                darr.resize(oarr.len(), 0);
            }
            for (i, &c) in oarr.iter().enumerate() {
                darr[i] += c;
            }
        }

        // Tiles
        if other.tile_disabled {
            self.tile_disabled = true;
        }
        if !self.tile_disabled {
            if other.tile_max_len > self.tile_max_len {
                self.tile_max_len = other.tile_max_len;
            }
            for (tile, ovec) in other.tile_counts {
                let entry = self
                    .tile_counts
                    .entry(tile)
                    .or_insert_with(|| vec![[0u32; 128]; ovec.len()]);
                if ovec.len() > entry.len() {
                    entry.resize(ovec.len(), [0u32; 128]);
                }
                for (pos, arr) in ovec.iter().enumerate() {
                    for q in 0..128 {
                        entry[pos][q] += arr[q];
                    }
                }
            }
        }

        // Kmer samples (flat buffer append with offset shift; zero per-read heap allocs!)
        if !other.kmer_ranges.is_empty() {
            let base = self.kmer_bytes.len() as u32;
            self.kmer_bytes.extend_from_slice(&other.kmer_bytes);
            self.kmer_ranges.reserve(other.kmer_ranges.len());
            for (idx, off, len) in other.kmer_ranges {
                self.kmer_ranges.push((idx, off + base, len));
            }
        }

        // OverRep local counts
        if !other.overrep_counts.is_empty() {
            if self.overrep_counts.is_empty() {
                self.overrep_counts = other.overrep_counts;
            } else {
                for (d, &s) in self
                    .overrep_counts
                    .iter_mut()
                    .zip(other.overrep_counts.iter())
                {
                    *d += s;
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModuleStatus {
    Pass,
    Warn,
    Fail,
}

impl ModuleStatus {
    pub fn lower(self) -> &'static str {
        match self {
            ModuleStatus::Pass => "pass",
            ModuleStatus::Warn => "warn",
            ModuleStatus::Fail => "fail",
        }
    }

    pub fn upper(self) -> &'static str {
        match self {
            ModuleStatus::Pass => "PASS",
            ModuleStatus::Warn => "WARN",
            ModuleStatus::Fail => "FAIL",
        }
    }
}

pub struct PerBaseQualityRow {
    pub label: String,
    pub mean: f64,
    pub median: f64,
    pub lower_q: f64,
    pub upper_q: f64,
    pub p10: f64,
    pub p90: f64,
}

pub struct PerTileResult {
    pub status: ModuleStatus,
    pub tiles: Vec<i32>,
    pub labels: Vec<String>,
    pub means: Vec<Vec<f64>>,
}

pub struct PerSeqQualityResult {
    pub status: ModuleStatus,
    pub rows: Vec<(i32, f64)>,
}

pub struct PerBaseContentRow {
    pub label: String,
    pub g: f64,
    pub a: f64,
    pub t: f64,
    pub c: f64,
}

pub struct PerSeqGcResult {
    pub status: ModuleStatus,
    pub counts: [f64; 101],
    pub theoretical: [f64; 101],
}

pub struct PerBaseNResult {
    pub status: ModuleStatus,
    pub rows: Vec<(String, f64)>,
}

pub struct SeqLengthResult {
    pub status: ModuleStatus,
    pub rows: Vec<(String, f64)>,
}

pub struct DuplicationResult {
    pub status: ModuleStatus,
    pub total_dedup_pct: f64,
    pub rows: Vec<(String, f64, f64)>,
}

pub struct OverRepRow {
    pub seq: String,
    pub count: u64,
    pub pct: f64,
    pub source: String,
}

pub struct OverRepResult {
    pub status: ModuleStatus,
    pub rows: Vec<OverRepRow>,
}

pub struct AdapterResult {
    pub status: ModuleStatus,
    pub too_short: bool,
    pub adapter_names: Vec<String>,
    pub labels: Vec<String>,
    pub enrichments: Vec<Vec<f64>>,
}

pub struct KmerRow {
    pub seq: String,
    pub scaled_count: u64,
    pub pvalue: f32,
    pub max_obs_exp: f32,
    pub max_pos_label: String,
    pub obs_exp_positions: Vec<f32>,
}

pub struct KmerResult {
    pub status: ModuleStatus,
    pub labels: Vec<String>,
    pub rows: Vec<KmerRow>,
}

pub struct FinalReport {
    pub filename: String,
    pub file_type: String,
    pub encoding: PhredEncoding,
    pub total_sequences: u64,
    pub filtered_sequences: u64,
    pub seq_len_str: String,
    pub pct_gc: u64,

    pub per_base_quality: Option<(ModuleStatus, Vec<PerBaseQualityRow>)>,
    pub per_tile_quality: Option<PerTileResult>,
    pub per_seq_quality: Option<PerSeqQualityResult>,
    pub per_base_content: Option<(ModuleStatus, Vec<PerBaseContentRow>)>,
    pub per_seq_gc: Option<PerSeqGcResult>,
    pub per_base_n: Option<PerBaseNResult>,
    pub seq_length: Option<SeqLengthResult>,
    pub duplication: Option<DuplicationResult>,
    pub overrepresented: Option<OverRepResult>,
    pub adapters: Option<AdapterResult>,
    pub kmers: Option<KmerResult>,
}

fn hist_total_u32(h: &[u32]) -> u64 {
    h.iter().map(|&v| v as u64).sum()
}

fn hist_mean_u32(h: &[u32], offset: i32) -> f64 {
    let mut sum: u64 = 0;
    let mut tot: u64 = 0;
    let start = offset.max(0) as usize;
    for (i, &c) in h.iter().enumerate().skip(start) {
        if c > 0 {
            let cu = c as u64;
            sum += cu * ((i as i32 - offset) as u64);
            tot += cu;
        }
    }
    if tot == 0 {
        0.0
    } else {
        sum as f64 / tot as f64
    }
}

fn hist_total(h: &[u64]) -> u64 {
    h.iter().sum()
}

fn hist_mean(h: &[u64], offset: i32) -> f64 {
    let mut sum: u64 = 0;
    let mut tot: u64 = 0;
    let start = offset.max(0) as usize;
    for (i, &c) in h.iter().enumerate().skip(start) {
        if c > 0 {
            sum += c * ((i as i32 - offset) as u64);
            tot += c;
        }
    }
    if tot == 0 {
        0.0
    } else {
        sum as f64 / tot as f64
    }
}

fn hist_percentile(h: &[u64], offset: i32, pct: u64) -> f64 {
    let total: u64 = hist_total(h);
    let target = (total * pct) / 100;
    let mut cum: u64 = 0;
    let start = offset.max(0) as usize;
    for (i, &c) in h.iter().enumerate().skip(start) {
        cum += c;
        if cum >= target {
            return (i as i32 - offset) as f64;
        }
    }
    -1.0
}

fn decode_kmer(code: usize, k: usize) -> String {
    let mut bytes = vec![b'A'; k];
    let mut c = code;
    for i in (0..k).rev() {
        bytes[i] = match c & 3 {
            0 => b'A',
            1 => b'C',
            2 => b'G',
            _ => b'T',
        };
        c >>= 2;
    }
    String::from_utf8(bytes).unwrap()
}

fn seq_length_size_distribution(min: i64, max: i64) -> (i64, i64) {
    let mut base: i64 = 1;
    while base > (max - min) && base > 1 {
        base /= 10;
    }
    let divisions = [1i64, 2, 5];
    let interval;
    'outer: loop {
        for &d in &divisions {
            let tester = base * d;
            if (max - min) / tester <= 50 {
                interval = tester;
                break 'outer;
            }
        }
        base *= 10;
    }
    let start = (min / interval) * interval;
    (start, interval)
}

pub fn build_final_report(
    filename: String,
    mut stats: WorkerStats,
    overrep: &OverRepBuilder,
    cfg: &Config,
) -> FinalReport {
    stats.finalize_local();

    let min_len = if stats.total_sequences == 0 {
        0
    } else {
        stats.min_len
    };
    let max_len = stats.max_len;
    let seq_len_str = if min_len == max_len {
        format!("{}", min_len)
    } else {
        format!("{}-{}", min_len, max_len)
    };
    let file_type = if stats.is_colorspace {
        "Colorspace converted to bases".to_string()
    } else {
        "Conventional base calls".to_string()
    };

    let sum_a: u64 = stats.pos_a.iter().sum();
    let sum_c: u64 = stats.pos_c.iter().sum();
    let sum_g: u64 = stats.pos_g.iter().sum();
    let sum_t: u64 = stats.pos_t.iter().sum();
    let acgt = sum_a + sum_c + sum_g + sum_t;
    let pct_gc = if acgt > 0 {
        ((sum_g + sum_c) * 100) / acgt
    } else {
        0
    };

    let min_q = if stats.max_qual_len == 0 {
        126
    } else {
        stats.min_qual_char
    };
    let encoding = detect_phred_encoding(min_q);
    let offset = encoding.offset;

    // 1. Per base sequence quality
    let per_base_quality = if cfg.limits.is_ignored("quality_base") || stats.max_qual_len == 0 {
        None
    } else {
        let groups = make_base_groups(stats.max_qual_len, cfg.nogroup, cfg.expgroup);
        let mut rows = Vec::with_capacity(groups.len());
        let mut warn = false;
        let mut fail = false;
        let err_lo = cfg.limits.get("quality_base_lower", "error");
        let err_med = cfg.limits.get("quality_base_median", "error");
        let warn_lo = cfg.limits.get("quality_base_lower", "warn");
        let warn_med = cfg.limits.get("quality_base_median", "warn");

        let q_stride = stats.qual_hist_u64_stride;
        let mut h_tmp = [0u64; 128];
        for g in &groups {
            let mut m_sum = 0.0;
            let mut m_cnt = 0usize;
            let mut p10_sum = 0.0;
            let mut p25_sum = 0.0;
            let mut p50_sum = 0.0;
            let mut p75_sum = 0.0;
            let mut p90_sum = 0.0;
            let mut p_cnt = 0usize;

            for pos in (g.lower - 1)..g.upper {
                for (q, slot) in h_tmp.iter_mut().enumerate() {
                    *slot = stats.qual_hist_u64[q * q_stride + pos];
                }
                let tot = hist_total(&h_tmp);
                if tot > 0 {
                    m_sum += hist_mean(&h_tmp, offset);
                    m_cnt += 1;
                }
                if tot > 100 {
                    p10_sum += hist_percentile(&h_tmp, offset, 10);
                    p25_sum += hist_percentile(&h_tmp, offset, 25);
                    p50_sum += hist_percentile(&h_tmp, offset, 50);
                    p75_sum += hist_percentile(&h_tmp, offset, 75);
                    p90_sum += hist_percentile(&h_tmp, offset, 90);
                    p_cnt += 1;
                }
            }
            let mean = if m_cnt > 0 { m_sum / m_cnt as f64 } else { 0.0 };
            let (p10, lower_q, median, upper_q, p90) = if p_cnt > 0 {
                let d = p_cnt as f64;
                (p10_sum / d, p25_sum / d, p50_sum / d, p75_sum / d, p90_sum / d)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };

            if lower_q < err_lo || median < err_med {
                fail = true;
            } else if lower_q < warn_lo || median < warn_med {
                warn = true;
            }
            rows.push(PerBaseQualityRow {
                label: g.to_string(),
                mean,
                median,
                lower_q,
                upper_q,
                p10,
                p90,
            });
        }
        let st = if fail {
            ModuleStatus::Fail
        } else if warn {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some((st, rows))
    };

    // 2. Per tile sequence quality
    let per_tile_quality = if stats.tile_disabled
        || stats.tile_max_len == 0
        || stats.tile_counts.is_empty()
    {
        None
    } else {
        let mut tiles: Vec<i32> = stats.tile_counts.keys().copied().collect();
        tiles.sort_unstable();
        let groups = make_base_groups(stats.tile_max_len, cfg.nogroup, cfg.expgroup);
        let labels: Vec<String> = groups.iter().map(|g| g.to_string()).collect();
        let mut tile_min_char = 126u8;
        if let Some(first_arr) = stats.tile_counts.get(&tiles[0]) {
            for pos_arr in first_arr {
                for (q, &c) in pos_arr.iter().enumerate() {
                    if c > 0 {
                        if (q as u8) < tile_min_char {
                            tile_min_char = q as u8;
                        }
                        break;
                    }
                }
            }
        }
        let tile_offset = detect_phred_encoding(tile_min_char).offset;

        let mut means = vec![vec![0.0f64; groups.len()]; tiles.len()];
        for (ti, &tile) in tiles.iter().enumerate() {
            let tdata = &stats.tile_counts[&tile];
            for (gi, g) in groups.iter().enumerate() {
                let mut m_sum = 0.0;
                let mut m_cnt = 0usize;
                for h in tdata.iter().take(g.upper.min(tdata.len())).skip(g.lower - 1) {
                    if hist_total_u32(h) > 0 {
                        m_sum += hist_mean_u32(h, tile_offset);
                        m_cnt += 1;
                    }
                }
                means[ti][gi] = if m_cnt > 0 { m_sum / m_cnt as f64 } else { 0.0 };
            }
        }
        let mut avg = vec![0.0f64; groups.len()];
        for row in &means {
            for (a, &v) in avg.iter_mut().zip(row.iter()) {
                *a += v;
            }
        }
        for a in &mut avg {
            *a /= tiles.len() as f64;
        }
        let mut max_dev = 0.0f64;
        for row in &mut means {
            for (v, &a) in row.iter_mut().zip(avg.iter()) {
                *v -= a;
                let d = v.abs();
                if d > max_dev {
                    max_dev = d;
                }
            }
        }
        let st = if max_dev > cfg.limits.get("tile", "error") {
            ModuleStatus::Fail
        } else if max_dev > cfg.limits.get("tile", "warn") {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some(PerTileResult {
            status: st,
            tiles,
            labels,
            means,
        })
    };

    // 3. Per sequence quality scores
    let per_seq_quality = if cfg.limits.is_ignored("quality_sequence")
        || stats.seq_qual_counts.iter().all(|&c| c == 0)
    {
        None
    } else {
        let min_q_avg = stats
            .seq_qual_counts
            .iter()
            .position(|&c| c > 0)
            .unwrap();
        let max_q_avg = stats
            .seq_qual_counts
            .iter()
            .rposition(|&c| c > 0)
            .unwrap();
        let mut rows = Vec::with_capacity(max_q_avg - min_q_avg + 1);
        let mut max_cnt = 0.0f64;
        let mut most_freq = 0i32;
        for q in min_q_avg..=max_q_avg {
            let phred = q as i32 - offset;
            let cnt = stats.seq_qual_counts[q] as f64;
            if cnt > max_cnt {
                max_cnt = cnt;
                most_freq = phred;
            }
            rows.push((phred, cnt));
        }
        let st = if (most_freq as f64) <= cfg.limits.get("quality_sequence", "error") {
            ModuleStatus::Fail
        } else if (most_freq as f64) <= cfg.limits.get("quality_sequence", "warn") {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some(PerSeqQualityResult { status: st, rows })
    };

    // 4. Per base sequence content
    let per_base_content = if cfg.limits.is_ignored("sequence") {
        None
    } else {
        let groups = make_base_groups(stats.pos_a.len(), cfg.nogroup, cfg.expgroup);
        let mut rows = Vec::with_capacity(groups.len());
        let mut warn = false;
        let mut fail = false;
        let err_lim = cfg.limits.get("sequence", "error");
        let warn_lim = cfg.limits.get("sequence", "warn");

        for g in &groups {
            let mut g_sum = 0u64;
            let mut a_sum = 0u64;
            let mut t_sum = 0u64;
            let mut c_sum = 0u64;
            for pos in (g.lower - 1)..g.upper {
                g_sum += stats.pos_g[pos];
                a_sum += stats.pos_a[pos];
                t_sum += stats.pos_t[pos];
                c_sum += stats.pos_c[pos];
            }
            let tot = (g_sum + a_sum + t_sum + c_sum) as f64;
            let pg = (g_sum as f64 / tot) * 100.0;
            let pa = (a_sum as f64 / tot) * 100.0;
            let pt = (t_sum as f64 / tot) * 100.0;
            let pc = (c_sum as f64 / tot) * 100.0;

            let d1 = (pt - pg).abs();
            let d2 = (pc - pa).abs();
            if d1 > err_lim || d2 > err_lim {
                fail = true;
            } else if d1 > warn_lim || d2 > warn_lim {
                warn = true;
            }
            rows.push(PerBaseContentRow {
                label: g.to_string(),
                g: pg,
                a: pa,
                t: pt,
                c: pc,
            });
        }
        let st = if fail {
            ModuleStatus::Fail
        } else if warn {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some((st, rows))
    };

    // 5. Per sequence GC content
    let per_seq_gc = if cfg.limits.is_ignored("gc_sequence") {
        None
    } else {
        let mut gc_dist = [0.0f64; 101];
        for (tlen, hist) in stats.gc_small.iter().enumerate() {
            if !hist.is_empty() && tlen > 0 {
                let model = GcModel::new(tlen);
                for (gc, &cnt) in hist.iter().enumerate() {
                    if cnt > 0 {
                        let cf = cnt as f64;
                        for &(pct, inc) in &model.models[gc] {
                            gc_dist[pct] += cf * inc;
                        }
                    }
                }
            }
        }
        for (&tlen, hist) in &stats.gc_large {
            if tlen > 0 {
                let model = GcModel::new(tlen);
                for (gc, &cnt) in hist.iter().enumerate() {
                    if cnt > 0 {
                        let cf = cnt as f64;
                        for &(pct, inc) in &model.models[gc] {
                            gc_dist[pct] += cf * inc;
                        }
                    }
                }
            }
        }

        let mut total_count = 0.0f64;
        let mut first_mode = 0usize;
        let mut mode_count = 0.0f64;
        for (i, &c) in gc_dist.iter().enumerate() {
            total_count += c;
            if c > mode_count {
                mode_count = c;
                first_mode = i;
            }
        }

        let peak = gc_dist[first_mode];
        let thresh = peak - peak / 10.0;
        let mut mode_sum = 0.0f64;
        let mut mode_duplicates = 0usize;
        let mut fell_off_top = true;
        for (i, &c) in gc_dist.iter().enumerate().skip(first_mode) {
            if c > thresh {
                mode_sum += i as f64;
                mode_duplicates += 1;
            } else {
                fell_off_top = false;
                break;
            }
        }
        let mut fell_off_bottom = true;
        for i in (0..first_mode).rev() {
            if gc_dist[i] > thresh {
                mode_sum += i as f64;
                mode_duplicates += 1;
            } else {
                fell_off_bottom = false;
                break;
            }
        }
        let mode = if fell_off_bottom || fell_off_top {
            first_mode as f64
        } else {
            mode_sum / mode_duplicates as f64
        };

        let mut stdev = 0.0f64;
        for (i, &c) in gc_dist.iter().enumerate() {
            stdev += (i as f64 - mode).powi(2) * c;
        }
        stdev = if total_count > 1.0 {
            (stdev / (total_count - 1.0)).sqrt()
        } else {
            0.0
        };

        let mut theoretical = [0.0f64; 101];
        let mut dev_pct = 0.0f64;
        for i in 0..101 {
            let p = normal_pdf(mode, stdev, i as f64);
            theoretical[i] = p * total_count;
            dev_pct += (theoretical[i] - gc_dist[i]).abs();
        }
        if total_count > 0.0 {
            dev_pct = (dev_pct / total_count) * 100.0;
        }

        let st = if dev_pct > cfg.limits.get("gc_sequence", "error") {
            ModuleStatus::Fail
        } else if dev_pct > cfg.limits.get("gc_sequence", "warn") {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some(PerSeqGcResult {
            status: st,
            counts: gc_dist,
            theoretical,
        })
    };

    // 6. Per base N content
    let per_base_n = if cfg.limits.is_ignored("n_content") {
        None
    } else {
        let max_p = stats.pos_n.len();
        let mut reads_at_pos = vec![0u64; max_p];
        let mut running = 0u64;
        for l in (1..stats.length_counts.len()).rev() {
            running += stats.length_counts[l];
            if l - 1 < max_p {
                reads_at_pos[l - 1] = running;
            }
        }
        let groups = make_base_groups(max_p, cfg.nogroup, cfg.expgroup);
        let mut rows = Vec::with_capacity(groups.len());
        let mut warn = false;
        let mut fail = false;
        let err_lim = cfg.limits.get("n_content", "error");
        let warn_lim = cfg.limits.get("n_content", "warn");

        for g in &groups {
            let mut n_sum = 0u64;
            let mut tot_sum = 0u64;
            for (pos, &tot) in reads_at_pos.iter().enumerate().take(g.upper).skip(g.lower - 1) {
                n_sum += stats.pos_n[pos];
                tot_sum += tot;
            }
            let pct = 100.0 * (n_sum as f64 / tot_sum as f64);
            if pct > err_lim {
                fail = true;
            } else if pct > warn_lim {
                warn = true;
            }
            rows.push((g.to_string(), pct));
        }
        let st = if fail {
            ModuleStatus::Fail
        } else if warn {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some(PerBaseNResult { status: st, rows })
    };

    // 7. Sequence Length Distribution
    let seq_length = if cfg.limits.is_ignored("sequence_length") {
        None
    } else {
        let mut len_min: i64 = -1;
        let mut len_max: i64 = 0;
        let mut distinct_lengths = 0usize;
        for (l, &c) in stats.length_counts.iter().enumerate() {
            if c > 0 {
                if len_min < 0 {
                    len_min = l as i64;
                }
                len_max = l as i64;
                distinct_lengths += 1;
            }
        }
        let mut rows = Vec::new();
        if len_min >= 0 {
            let adj_min = if len_min > 0 { len_min - 1 } else { len_min };
            let adj_max = len_max + 1;
            let (start, interval) = seq_length_size_distribution(adj_min, adj_max);
            let mut num_bins = 0usize;
            let mut cur = start;
            while cur <= adj_max {
                num_bins += 1;
                cur += interval;
            }
            let mut bins = Vec::with_capacity(num_bins);
            for i in 0..num_bins {
                let lo = start + interval * (i as i64);
                let hi = (start + interval * ((i + 1) as i64) - 1).min(adj_max);
                let mut cnt = 0.0f64;
                for l in lo..=hi {
                    if l >= 0 && (l as usize) < stats.length_counts.len() {
                        cnt += stats.length_counts[l as usize] as f64;
                    }
                }
                let label = if interval == 1 {
                    format!("{}", lo)
                } else {
                    format!("{}-{}", lo, hi)
                };
                bins.push((label, cnt));
            }
            for (idx, (label, cnt)) in bins.iter().enumerate() {
                if (idx == 0 || idx + 1 == bins.len()) && *cnt == 0.0 {
                    continue;
                }
                rows.push((label.clone(), *cnt));
            }
        }
        let has_zero = !stats.length_counts.is_empty() && stats.length_counts[0] > 0;
        let st = if cfg.limits.get("sequence_length", "error") != 0.0 && has_zero {
            ModuleStatus::Fail
        } else if cfg.limits.get("sequence_length", "warn") != 0.0 && distinct_lengths > 1 {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some(SeqLengthResult { status: st, rows })
    };

    // 8 & 9. Sequence Duplication Levels + Overrepresented Sequences
    let mut combined_counts = overrep.counts.clone();
    if !stats.overrep_counts.is_empty() {
        for (i, &c) in stats.overrep_counts.iter().enumerate() {
            if i < combined_counts.len() {
                combined_counts[i] += c;
            }
        }
    }
    let total_overrep_seqs = stats.total_sequences;

    let duplication = if cfg.limits.is_ignored("duplication") {
        None
    } else {
        let mut dup_hist: BTreeMap<u64, u64> = BTreeMap::new();
        for &c in &combined_counts {
            if c > 0 {
                *dup_hist.entry(c).or_insert(0) += 1;
            }
        }
        let mut dedup_bins = [0.0f64; 16];
        let mut total_bins = [0.0f64; 16];
        let mut total_dedup = 0.0f64;
        let mut total_all = 0.0f64;

        for (&dup_level, &seq_count) in &dup_hist {
            let corrected = duplication_corrected_count(
                overrep.count_at_unique_limit,
                total_overrep_seqs,
                dup_level,
                seq_count,
            );
            total_dedup += corrected;
            total_all += corrected * (dup_level as f64);

            let slot = dup_level - 1;
            let bin = if slot > 9999 {
                15
            } else if slot > 4999 {
                14
            } else if slot > 999 {
                13
            } else if slot > 499 {
                12
            } else if slot > 99 {
                11
            } else if slot > 49 {
                10
            } else if slot > 9 {
                9
            } else {
                slot as usize
            };
            dedup_bins[bin] += corrected;
            total_bins[bin] += corrected * (dup_level as f64);
        }

        let bin_labels = [
            "1", "2", "3", "4", "5", "6", "7", "8", "9", ">10", ">50", ">100", ">500", ">1k",
            ">5k", ">10k+",
        ];
        let mut rows = Vec::with_capacity(16);
        for i in 0..16 {
            let dp = if total_dedup > 0.0 {
                (dedup_bins[i] / total_dedup) * 100.0
            } else {
                0.0
            };
            let tp = if total_all > 0.0 {
                (total_bins[i] / total_all) * 100.0
            } else {
                0.0
            };
            rows.push((bin_labels[i].to_string(), dp, tp));
        }
        let total_dedup_pct = if total_all > 0.0 {
            (total_dedup / total_all) * 100.0
        } else {
            100.0
        };
        let st = if total_dedup_pct < cfg.limits.get("duplication", "error") {
            ModuleStatus::Fail
        } else if total_dedup_pct < cfg.limits.get("duplication", "warn") {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some(DuplicationResult {
            status: st,
            total_dedup_pct,
            rows,
        })
    };

    let overrepresented = if cfg.limits.is_ignored("overrepresented") {
        None
    } else {
        let warn_lim = cfg.limits.get("overrepresented", "warn");
        let err_lim = cfg.limits.get("overrepresented", "error");
        let finder = ContaminantFinder::new(&cfg.contaminants);
        let mut hits: Vec<OverRepRow> = Vec::new();
        if total_overrep_seqs > 0 {
            for (i, &c) in combined_counts.iter().enumerate() {
                let pct = (c as f64 / total_overrep_seqs as f64) * 100.0;
                if pct > warn_lim {
                    let seq_bytes = &overrep.keys[i];
                    let source = finder
                        .find_hit(seq_bytes)
                        .map(|h| h.display_string())
                        .unwrap_or_else(|| "No Hit".to_string());
                    hits.push(OverRepRow {
                        seq: String::from_utf8_lossy(seq_bytes).into_owned(),
                        count: c,
                        pct,
                        source,
                    });
                }
            }
        }
        hits.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.seq.cmp(&b.seq)));
        let st = if !hits.is_empty() && hits[0].pct > err_lim {
            ModuleStatus::Fail
        } else if !hits.is_empty() {
            ModuleStatus::Warn
        } else {
            ModuleStatus::Pass
        };
        Some(OverRepResult {
            status: st,
            rows: hits,
        })
    };

    // 10. Adapter Content
    let adapters = if cfg.limits.is_ignored("adapter") {
        None
    } else {
        let longest_adapter = stats.longest_adapter;
        let longest_seq = stats.max_adapter_seq_len;
        let adapter_names: Vec<String> = cfg.adapters.iter().map(|a| a.name.clone()).collect();
        if longest_adapter > longest_seq {
            Some(AdapterResult {
                status: ModuleStatus::Warn,
                too_short: true,
                adapter_names,
                labels: Vec::new(),
                enrichments: Vec::new(),
            })
        } else {
            let groups = make_base_groups(longest_seq, cfg.nogroup, cfg.expgroup);
            let labels: Vec<String> = groups.iter().map(|g| g.to_string()).collect();
            let mut enrichments = vec![vec![0.0f64; groups.len()]; cfg.adapters.len()];
            let err_lim = cfg.limits.get("adapter", "error");
            let warn_lim = cfg.limits.get("adapter", "warn");
            let mut warn = false;
            let mut fail = false;
            let tot_f = stats.total_sequences as f64;

            for (a_idx, erow) in enrichments.iter_mut().enumerate().take(cfg.adapters.len()) {
                let mut cum = vec![0u64; longest_seq];
                let starts = &stats.adapter_starts[a_idx];
                let mut acc = 0u64;
                for i in 0..longest_seq {
                    if i < starts.len() {
                        acc += starts[i];
                    }
                    cum[i] = acc;
                }
                for (gi, g) in groups.iter().enumerate() {
                    let mut sum = 0.0f64;
                    for &c in cum.iter().take(g.upper.min(longest_seq)).skip(g.lower - 1) {
                        sum += (c as f64 * 100.0) / tot_f;
                    }
                    let val = sum / ((g.upper - g.lower + 1) as f64);
                    if val > err_lim {
                        fail = true;
                    } else if val > warn_lim {
                        warn = true;
                    }
                    erow[gi] = val;
                }
            }
            let st = if fail {
                ModuleStatus::Fail
            } else if warn {
                ModuleStatus::Warn
            } else {
                ModuleStatus::Pass
            };
            Some(AdapterResult {
                status: st,
                too_short: false,
                adapter_names,
                labels,
                enrichments,
            })
        }
    };

    // 11. Kmer Content — aggregate the compact 1-in-50 sampled reads once in exact global order!
    let kmers = if cfg.limits.is_ignored("kmer") {
        None
    } else {
        let k = stats.kmer_size;
        let kmer_space = 1usize << (2 * k);
        let mask = kmer_space - 1;
        stats.kmer_ranges.sort_unstable_by_key(|&(idx, _, _)| idx);

        let kmer_longest = stats
            .kmer_ranges
            .iter()
            .map(|&(_, _, l)| l as usize)
            .max()
            .unwrap_or(0);
        let max_kmer_pos = if kmer_longest >= k {
            kmer_longest - k + 1
        } else {
            0
        };
        let mut kmer_total_at_pos = vec![0u64; max_kmer_pos];
        let mut kmer_counts = vec![0u64; kmer_space];

        let use_flat = max_kmer_pos > 0 && kmer_space.saturating_mul(max_kmer_pos) <= 4_194_304;
        let mut kmer_pos_flat: Vec<u32> = if use_flat {
            vec![0u32; kmer_space * max_kmer_pos]
        } else {
            Vec::new()
        };
        let mut kmer_pvec_lens: Vec<u16> = if use_flat {
            vec![0u16; kmer_space]
        } else {
            Vec::new()
        };
        let mut kmer_positions: Vec<Vec<u32>> = if use_flat {
            Vec::new()
        } else {
            vec![Vec::new(); kmer_space]
        };

        let kbytes = stats.kmer_bytes.as_slice();
        for &(_, off, slen) in &stats.kmer_ranges {
            let len = slen as usize;
            if len < k {
                continue;
            }
            let seq = &kbytes[off as usize..off as usize + len];
            let num_pos = len - k + 1;
            let mut code = 0usize;
            let mut valid_run = 0usize;
            for (i, &b) in seq.iter().enumerate() {
                let bits = match b & 0xDF {
                    b'A' => 0usize,
                    b'C' => 1usize,
                    b'G' => 2usize,
                    b'T' => 3usize,
                    _ => {
                        valid_run = 0;
                        code = 0;
                        continue;
                    }
                };
                code = ((code << 2) | bits) & mask;
                valid_run += 1;
                if valid_run >= k {
                    let pos = i + 1 - k;
                    kmer_total_at_pos[pos] += 1;
                    kmer_counts[code] += 1;
                    if use_flat {
                        let pl = kmer_pvec_lens[code] as usize;
                        if pl == 0 {
                            // Exact FastQC v0.11.2: first occurrence initializes to num_pos
                            kmer_pvec_lens[code] = num_pos as u16;
                        } else if pos >= pl {
                            // Exact FastQC v0.11.2: subsequent occurrence expands to pos + 1
                            kmer_pvec_lens[code] = (pos + 1) as u16;
                        }
                        kmer_pos_flat[code * max_kmer_pos + pos] += 1;
                    } else {
                        let pvec = &mut kmer_positions[code];
                        if pvec.is_empty() {
                            pvec.resize(num_pos, 0);
                        } else if pos >= pvec.len() {
                            pvec.resize(pos + 1, 0);
                        }
                        pvec[pos] += 1;
                    }
                }
            }
        }

        let groups: Vec<BaseGroup> = make_base_groups(max_kmer_pos, cfg.nogroup, cfg.expgroup);
        let labels: Vec<String> = groups.iter().map(|g| g.to_string()).collect();
        let total_kmers: u64 = kmer_total_at_pos.iter().sum();
        let four_pow_k = 4.0f64.powi(k as i32);

        let mut enriched: Vec<KmerRow> = Vec::new();
        if total_kmers > 0 && !groups.is_empty() {
            let group_totals: Vec<u64> = groups
                .iter()
                .map(|g| {
                    kmer_total_at_pos
                        .iter()
                        .take(g.upper.min(kmer_total_at_pos.len()))
                        .skip(g.lower - 1)
                        .sum()
                })
                .collect();

            let mut obs_exp = vec![0.0f32; groups.len()];
            for code in 0..kmer_space {
                let kcount = kmer_counts[code];
                if kcount == 0 {
                    continue;
                }
                let expected_prop = (kcount as f32) / (total_kmers as f32);
                let pvec: &[u32] = if use_flat {
                    let pl = kmer_pvec_lens[code] as usize;
                    &kmer_pos_flat[code * max_kmer_pos..code * max_kmer_pos + pl]
                } else {
                    kmer_positions[code].as_slice()
                };
                let mut lowest_p = 1.0f32;
                let mut max_oe = 0.0f32;
                let mut max_g = 0usize;

                for (gi, g) in groups.iter().enumerate() {
                    let obs: u64 = pvec
                        .iter()
                        .take(g.upper.min(pvec.len()))
                        .skip(g.lower - 1)
                        .map(|&v| v as u64)
                        .sum();
                    let gt_eff = if pvec.len() < g.upper {
                        kmer_total_at_pos
                            .iter()
                            .take(g.upper.min(pvec.len()).min(kmer_total_at_pos.len()))
                            .skip(g.lower - 1)
                            .sum()
                    } else {
                        group_totals[gi]
                    };
                    let exp_cnt = expected_prop * (gt_eff as f32);
                    let oe = (obs as f32) / exp_cnt;
                    obs_exp[gi] = oe;
                    if oe > max_oe {
                        max_oe = oe;
                        max_g = gi;
                    }
                    if oe > 5.0 && (obs as f32) > exp_cnt {
                        let p = (binomial_survival(gt_eff as i64, expected_prop as f64, obs as i64)
                            * four_pow_k) as f32;
                        if (p as f64) < 0.01 && p < lowest_p {
                            lowest_p = p;
                        }
                    }
                }
                if (lowest_p as f64) < 0.01 {
                    enriched.push(KmerRow {
                        seq: decode_kmer(code, k),
                        scaled_count: kcount * 5,
                        pvalue: lowest_p,
                        max_obs_exp: max_oe,
                        max_pos_label: labels[max_g].clone(),
                        obs_exp_positions: obs_exp.clone(),
                    });
                }
            }
        }
        enriched.sort_by(|a, b| {
            b.max_obs_exp
                .total_cmp(&a.max_obs_exp)
                .then_with(|| a.seq.cmp(&b.seq))
        });
        enriched.truncate(20);

        let st = if !enriched.is_empty() {
            let neg_log10 = -(enriched[0].pvalue as f64).log10();
            if neg_log10 > cfg.limits.get("kmer", "error") {
                ModuleStatus::Fail
            } else if neg_log10 > cfg.limits.get("kmer", "warn") {
                ModuleStatus::Warn
            } else {
                ModuleStatus::Pass
            }
        } else {
            ModuleStatus::Pass
        };
        Some(KmerResult {
            status: st,
            labels,
            rows: enriched,
        })
    };

    FinalReport {
        filename,
        file_type,
        encoding,
        total_sequences: stats.total_sequences,
        filtered_sequences: stats.filtered_sequences,
        seq_len_str,
        pct_gc,
        per_base_quality,
        per_tile_quality,
        per_seq_quality,
        per_base_content,
        per_seq_gc,
        per_base_n,
        seq_length,
        duplication,
        overrepresented,
        adapters,
        kmers,
    }
}
