use crate::bed::Record;
use crate::simd;
use rayon::prelude::*;

/// Compact flat interval index per chromosome for O(log M + k) overlap queries
/// and SIMD-accelerated overlap counting.
#[derive(Default)]
pub struct ChromIndex {
    pub starts: Vec<u64>,     // effective starts (sorted ascending)
    pub ends: Vec<u64>,       // effective ends
    pub max_ends: Vec<u64>,   // monotonic prefix max of `ends`
    pub rec_idx: Vec<u32>,    // index into original `records` slice
}

impl ChromIndex {
    pub fn build(records: &[Record], num_chroms: usize) -> Vec<Self> {
        let mut counts = vec![0usize; num_chroms];
        for r in records {
            let c = r.chrom as usize;
            if c < num_chroms {
                counts[c] += 1;
            }
        }
        let mut buckets: Vec<Vec<u32>> = counts.into_iter().map(Vec::with_capacity).collect();
        for (i, r) in records.iter().enumerate() {
            let c = r.chrom as usize;
            if c < num_chroms {
                buckets[c].push(i as u32);
            }
        }

        buckets
            .into_par_iter()
            .map(|mut idxs| {
                if idxs.is_empty() {
                    return ChromIndex::default();
                }
                let mut already_sorted = true;
                let mut prev_s = 0u64;
                for &idx in &idxs {
                    let s = records[idx as usize].eff_bounds().0;
                    if s < prev_s {
                        already_sorted = false;
                        break;
                    }
                    prev_s = s;
                }
                if !already_sorted {
                    idxs.sort_unstable_by_key(|&idx| {
                        let r = &records[idx as usize];
                        (r.eff_bounds().0, idx)
                    });
                }

                let n = idxs.len();
                let mut starts = Vec::with_capacity(n);
                let mut ends = Vec::with_capacity(n);
                for &idx in &idxs {
                    let r = &records[idx as usize];
                    let (es, ee) = r.eff_bounds();
                    starts.push(es);
                    ends.push(ee);
                }
                let mut max_ends = vec![0u64; n];
                simd::prefix_max_u64(&ends, &mut max_ends);

                ChromIndex {
                    starts,
                    ends,
                    max_ends,
                    rec_idx: idxs,
                }
            })
            .collect()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    /// Return candidate index slice `[lo..hi)` containing ALL intervals overlapping `[q_start, q_end)`.
    #[inline]
    pub fn candidate_range(&self, q_start: u64, q_end: u64) -> (usize, usize) {
        if self.starts.is_empty() {
            return (0, 0);
        }
        // hi: first index with starts[i] >= q_end
        let hi = self.starts.partition_point(|&s| s < q_end);
        if hi == 0 {
            return (0, 0);
        }
        // lo: first index with max_ends[i] > q_start
        let lo = self.max_ends[..hi].partition_point(|&m| m <= q_start);
        (lo, hi)
    }

    /// SIMD-accelerated overlap count for simple (no strand/fraction) queries.
    #[inline]
    pub fn count_overlaps_simple(&self, q_start: u64, q_end: u64) -> u64 {
        let (lo, hi) = self.candidate_range(q_start, q_end);
        if lo >= hi {
            return 0;
        }
        simd::count_gt_u64(&self.ends[lo..hi], q_start)
    }

    /// Fast boolean overlap check for simple (`-u` / `-v`) queries.
    #[inline]
    pub fn has_any_overlap_simple(&self, q_start: u64, q_end: u64) -> bool {
        let (lo, hi) = self.candidate_range(q_start, q_end);
        if lo >= hi {
            return false;
        }
        // Because max_ends[hi - 1] > q_start and max_ends[lo] > q_start,
        // ends[lo] is GUARANTEED > q_start!
        // Proof: max_ends[lo] > q_start and (lo == 0 || max_ends[lo - 1] <= q_start),
        // so max_ends[lo] == ends[lo] > q_start! O(log M) exact existence check!
        debug_assert!(self.ends[lo] > q_start);
        true
    }
}

/// UCSC 16kb-leaf bin ordering used by BEDTools (`_binFirstShift = 14`, `_binNextShift = 3`).
/// Returns `(level, bin_in_level)` where `level = 0` is the deepest 16kb leaf level and `level = 5` is root,
/// matching BEDTools's leaf-to-root, left-to-right bin traversal order.
#[inline]
pub fn ucsc_bin_order(start: u64, end: u64) -> (u32, u32) {
    let mut s = start >> 14;
    let mut e = end.saturating_sub(1) >> 14;
    for level in 0u32..5 {
        if s == e {
            return (level, s as u32);
        }
        s >>= 3;
        e >>= 3;
    }
    (5, 0)
}
