use std::collections::{BTreeMap, HashMap};

use crate::filter::FilterResult;
use crate::simd::{self, FpReadMetrics};

const U32_FLUSH_THRESHOLD: u32 = 2_000_000;

#[derive(Clone, Debug, Default)]
pub struct CycleSlot {
    pub base_cnt: [u64; 5], // A, T, C, G, N
    pub qual_sum: [u64; 5], // A, T, C, G, total
}

#[derive(Clone, Debug)]
pub struct ReadStats {
    pub total_reads: u64,
    pub total_bases: u64,
    pub q20_bases: u64,
    pub q30_bases: u64,
    pub gc_bases: u64,
    pub cycles: Vec<CycleSlot>,
    pub kmer_count: Box<[u64; 1024]>,
    // L1-cache-resident u32 accumulators flushed into u64 every 2M reads and on finalize/merge
    cyc_base_u32: Vec<[u32; 5]>,
    cyc_qual_u32: Vec<[u32; 5]>,
    kmer_u32: Box<[u32; 1024]>,
    pending_reads: u32,
}

impl Default for ReadStats {
    fn default() -> Self {
        Self {
            total_reads: 0,
            total_bases: 0,
            q20_bases: 0,
            q30_bases: 0,
            gc_bases: 0,
            cycles: Vec::with_capacity(256),
            kmer_count: Box::new([0u64; 1024]),
            cyc_base_u32: Vec::with_capacity(256),
            cyc_qual_u32: Vec::with_capacity(256),
            kmer_u32: Box::new([0u32; 1024]),
            pending_reads: 0,
        }
    }
}

impl ReadStats {
    #[inline]
    pub fn record(&mut self, seq: &[u8], qual: &[u8], m: &FpReadMetrics) {
        let len = seq.len().min(qual.len());
        self.total_reads += 1;
        self.total_bases += len as u64;
        self.q20_bases += m.q20_bases as u64;
        self.q30_bases += m.q30_bases as u64;
        self.gc_bases += m.gc_bases as u64;

        if len > self.cyc_base_u32.len() {
            self.cyc_base_u32.resize(len, [0u32; 5]);
            self.cyc_qual_u32.resize(len, [0u32; 5]);
        }

        simd::accum_cycle_kmer(
            seq,
            qual,
            &mut self.cyc_base_u32,
            &mut self.cyc_qual_u32,
            &mut self.kmer_u32,
        );

        self.pending_reads += 1;
        if self.pending_reads >= U32_FLUSH_THRESHOLD {
            self.flush_u32();
        }
    }

    pub fn flush_u32(&mut self) {
        if self.pending_reads == 0 {
            return;
        }
        let n = self.cyc_base_u32.len();
        if n > self.cycles.len() {
            self.cycles.resize_with(n, CycleSlot::default);
        }
        for i in 0..n {
            let slot = &mut self.cycles[i];
            let b = &mut self.cyc_base_u32[i];
            let q = &mut self.cyc_qual_u32[i];
            for k in 0..5 {
                slot.base_cnt[k] += b[k] as u64;
                slot.qual_sum[k] += q[k] as u64;
                b[k] = 0;
                q[k] = 0;
            }
        }
        for i in 0..1024 {
            self.kmer_count[i] += self.kmer_u32[i] as u64;
            self.kmer_u32[i] = 0;
        }
        self.pending_reads = 0;
    }

    pub fn merge_from(&mut self, other: &mut ReadStats) {
        self.flush_u32();
        other.flush_u32();
        self.total_reads += other.total_reads;
        self.total_bases += other.total_bases;
        self.q20_bases += other.q20_bases;
        self.q30_bases += other.q30_bases;
        self.gc_bases += other.gc_bases;
        if other.cycles.len() > self.cycles.len() {
            self.cycles.resize_with(other.cycles.len(), CycleSlot::default);
        }
        for (dst, src) in self.cycles.iter_mut().zip(other.cycles.iter()) {
            for k in 0..5 {
                dst.base_cnt[k] += src.base_cnt[k];
                dst.qual_sum[k] += src.qual_sum[k];
            }
        }
        for i in 0..1024 {
            self.kmer_count[i] += other.kmer_count[i];
        }
    }

    pub fn mean_length(&self) -> u64 {
        if self.total_reads == 0 {
            0
        } else {
            self.total_bases / self.total_reads
        }
    }

    pub fn total_cycles(&self) -> usize {
        self.cycles.len().max(self.cyc_base_u32.len())
    }
}

#[derive(Clone, Debug, Default)]
pub struct FilteringStats {
    pub passed_filter_reads: u64,
    pub low_quality_reads: u64,
    pub too_many_n_reads: u64,
    pub too_short_reads: u64,
    pub too_long_reads: u64,
    pub low_complexity_reads: u64,
    pub corrected_reads: u64,
    pub corrected_bases: u64,
}

impl FilteringStats {
    #[inline]
    pub fn record_fail(&mut self, reason: FilterResult, count: u64) {
        match reason {
            FilterResult::Pass => self.passed_filter_reads += count,
            FilterResult::FailQuality => self.low_quality_reads += count,
            FilterResult::FailNBase => self.too_many_n_reads += count,
            FilterResult::FailTooShort => self.too_short_reads += count,
            FilterResult::FailTooLong => self.too_long_reads += count,
            FilterResult::FailLowComplexity => self.low_complexity_reads += count,
        }
    }

    pub fn merge_from(&mut self, o: &FilteringStats) {
        self.passed_filter_reads += o.passed_filter_reads;
        self.low_quality_reads += o.low_quality_reads;
        self.too_many_n_reads += o.too_many_n_reads;
        self.too_short_reads += o.too_short_reads;
        self.too_long_reads += o.too_long_reads;
        self.low_complexity_reads += o.low_complexity_reads;
        self.corrected_reads += o.corrected_reads;
        self.corrected_bases += o.corrected_bases;
    }
}

#[derive(Clone, Debug, Default)]
pub struct AdapterStats {
    pub adapter_trimmed_reads: u64,
    pub adapter_trimmed_bases: u64,
    pub r1_adapter_counts: HashMap<String, u64>,
    pub r2_adapter_counts: HashMap<String, u64>,
}

impl AdapterStats {
    #[inline]
    pub fn record_trim(&mut self, is_r2: bool, trimmed_slice: &[u8]) {
        if trimmed_slice.is_empty() {
            return;
        }
        self.adapter_trimmed_reads += 1;
        self.adapter_trimmed_bases += trimmed_slice.len() as u64;
        let map = if is_r2 {
            &mut self.r2_adapter_counts
        } else {
            &mut self.r1_adapter_counts
        };
        let key_len = trimmed_slice.len().min(32);
        if let Ok(s) = std::str::from_utf8(&trimmed_slice[..key_len]) {
            if let Some(v) = map.get_mut(s) {
                *v += 1;
            } else if map.len() < 4096 {
                map.insert(s.to_string(), 1);
            }
        }
    }

    pub fn merge_from(&mut self, o: &AdapterStats) {
        self.adapter_trimmed_reads += o.adapter_trimmed_reads;
        self.adapter_trimmed_bases += o.adapter_trimmed_bases;
        for (k, &v) in &o.r1_adapter_counts {
            if let Some(cur) = self.r1_adapter_counts.get_mut(k) {
                *cur += v;
            } else if self.r1_adapter_counts.len() < 8192 {
                self.r1_adapter_counts.insert(k.clone(), v);
            }
        }
        for (k, &v) in &o.r2_adapter_counts {
            if let Some(cur) = self.r2_adapter_counts.get_mut(k) {
                *cur += v;
            } else if self.r2_adapter_counts.len() < 8192 {
                self.r2_adapter_counts.insert(k.clone(), v);
            }
        }
    }

    pub fn r1_sorted(&self) -> BTreeMap<&str, u64> {
        self.r1_adapter_counts
            .iter()
            .map(|(k, &v)| (k.as_str(), v))
            .collect()
    }

    pub fn r2_sorted(&self) -> BTreeMap<&str, u64> {
        self.r2_adapter_counts
            .iter()
            .map(|(k, &v)| (k.as_str(), v))
            .collect()
    }
}

pub const INSERT_SIZE_MAX: usize = 512;

#[derive(Clone, Debug)]
pub struct InsertSizeStats {
    pub histogram: Box<[u64; INSERT_SIZE_MAX]>,
    pub unknown: u64,
}

impl Default for InsertSizeStats {
    fn default() -> Self {
        Self {
            histogram: Box::new([0u64; INSERT_SIZE_MAX]),
            unknown: 0,
        }
    }
}

impl InsertSizeStats {
    #[inline]
    pub fn record(&mut self, insert_size: Option<usize>) {
        match insert_size {
            Some(sz) if sz < INSERT_SIZE_MAX => self.histogram[sz] += 1,
            _ => self.unknown += 1,
        }
    }

    pub fn merge_from(&mut self, o: &InsertSizeStats) {
        for i in 0..INSERT_SIZE_MAX {
            self.histogram[i] += o.histogram[i];
        }
        self.unknown += o.unknown;
    }

    pub fn peak(&self) -> usize {
        let mut best_idx = 0usize;
        let mut best_val = 0u64;
        for i in 0..INSERT_SIZE_MAX {
            if self.histogram[i] > best_val {
                best_val = self.histogram[i];
                best_idx = i;
            }
        }
        best_idx
    }
}

const DUP_BITS: usize = 1 << 22;
const DUP_WORDS: usize = DUP_BITS / 64;

#[derive(Clone, Debug)]
pub struct DupStats {
    pub enabled: bool,
    pub total_items: u64,
    pub bits: Vec<u64>,
}

impl DupStats {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            total_items: 0,
            bits: if enabled { vec![0u64; DUP_WORDS] } else { Vec::new() },
        }
    }

    #[inline]
    fn hash_seq(seq: &[u8]) -> u64 {
        let n = seq.len().min(32);
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in &seq[..n] {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    pub fn record_se(&mut self, s1: &[u8]) {
        if !self.enabled {
            return;
        }
        self.total_items += 1;
        let idx = (Self::hash_seq(s1) as usize) & (DUP_BITS - 1);
        self.bits[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn record_pe(&mut self, s1: &[u8], s2: &[u8]) {
        if !self.enabled {
            return;
        }
        self.total_items += 1;
        let h1 = Self::hash_seq(s1);
        let h2 = Self::hash_seq(s2).rotate_left(17);
        let idx = ((h1 ^ h2) as usize) & (DUP_BITS - 1);
        self.bits[idx >> 6] |= 1u64 << (idx & 63);
    }

    pub fn merge_from(&mut self, o: &DupStats) {
        if !self.enabled || !o.enabled {
            return;
        }
        self.total_items += o.total_items;
        for (a, &b) in self.bits.iter_mut().zip(o.bits.iter()) {
            *a |= b;
        }
    }

    pub fn rate(&self) -> f64 {
        if !self.enabled || self.total_items == 0 {
            return 0.0;
        }
        let occupied: u64 = self.bits.iter().map(|w| w.count_ones() as u64).sum();
        let m = DUP_BITS as f64;
        let occ = occupied as f64;
        let unique = if occ >= m {
            self.total_items as f64
        } else if occ <= 0.0 {
            0.0
        } else {
            (-m * (1.0 - occ / m).ln()).min(self.total_items as f64)
        };
        let dup = (self.total_items as f64 - unique).max(0.0);
        dup / (self.total_items as f64)
    }
}

#[derive(Clone, Debug)]
pub struct WorkerStats {
    pub r1_before: ReadStats,
    pub r2_before: ReadStats,
    pub r1_after: ReadStats,
    pub r2_after: ReadStats,
    /// Shared bucket for untrimmed, uncorrected passing reads (recorded ONCE, folded into both before & after!)
    pub r1_both: ReadStats,
    pub r2_both: ReadStats,
    pub merged_after: ReadStats,
    pub filtering: FilteringStats,
    pub adapter: AdapterStats,
    pub insert_size: InsertSizeStats,
    pub dup: DupStats,
}

impl WorkerStats {
    pub fn new(eval_dup: bool) -> Self {
        Self {
            r1_before: ReadStats::default(),
            r2_before: ReadStats::default(),
            r1_after: ReadStats::default(),
            r2_after: ReadStats::default(),
            r1_both: ReadStats::default(),
            r2_both: ReadStats::default(),
            merged_after: ReadStats::default(),
            filtering: FilteringStats::default(),
            adapter: AdapterStats::default(),
            insert_size: InsertSizeStats::default(),
            dup: DupStats::new(eval_dup),
        }
    }

    pub fn finalize(&mut self) {
        self.r1_before.flush_u32();
        self.r2_before.flush_u32();
        self.r1_after.flush_u32();
        self.r2_after.flush_u32();
        self.r1_both.flush_u32();
        self.r2_both.flush_u32();
        self.merged_after.flush_u32();
        if self.r1_both.total_reads > 0 {
            let mut b1 = std::mem::take(&mut self.r1_both);
            let mut b1_copy = b1.clone();
            self.r1_before.merge_from(&mut b1);
            self.r1_after.merge_from(&mut b1_copy);
        }
        if self.r2_both.total_reads > 0 {
            let mut b2 = std::mem::take(&mut self.r2_both);
            let mut b2_copy = b2.clone();
            self.r2_before.merge_from(&mut b2);
            self.r2_after.merge_from(&mut b2_copy);
        }
    }

    pub fn merge_from(&mut self, o: &mut WorkerStats) {
        o.finalize();
        self.finalize();
        self.r1_before.merge_from(&mut o.r1_before);
        self.r2_before.merge_from(&mut o.r2_before);
        self.r1_after.merge_from(&mut o.r1_after);
        self.r2_after.merge_from(&mut o.r2_after);
        self.merged_after.merge_from(&mut o.merged_after);
        self.filtering.merge_from(&o.filtering);
        self.adapter.merge_from(&o.adapter);
        self.insert_size.merge_from(&o.insert_size);
        self.dup.merge_from(&o.dup);
    }
}

pub fn decode_5mer(code: usize) -> [u8; 5] {
    const LUT: [u8; 4] = [b'A', b'T', b'C', b'G'];
    [
        LUT[(code >> 8) & 3],
        LUT[(code >> 6) & 3],
        LUT[(code >> 4) & 3],
        LUT[(code >> 2) & 3],
        LUT[code & 3],
    ]
}
