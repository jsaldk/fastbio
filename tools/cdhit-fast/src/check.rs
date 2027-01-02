//! One query against one table of representatives: word counting (CountWords), candidate
//! ordering, and per-pair evaluation (diag test + banded alignment + identity/coverage rules).
//! Evaluation of a pair never depends on clustering state, so pairs can be evaluated in any
//! order and on any device; the clustering engine then applies CD-HIT's ordering rules.

use crate::align::{band_align, band_align_c, diag_test, AlnOut, AlnParams, DiagOut, QueryAap, Scoring, Scratch};
use crate::naa_stat::{NAA_STAT, NAA_STAT_START_PERCENT};
use crate::options::Options;
use crate::words::{comp_word, Encoder, Index, WordMeta, WordSlice, CNT_OVERFLOW, CNT_SHIFT, REP_MASK};

/// Clustering-wide constants.
pub struct Ctx {
    /// banded DP kernel: -1 = Rust reference, else C kernel level (2 AVX-512, 1 AVX2, 0 scalar)
    pub band_level: i32,
    /// re-align GPU-aligned pairs on the CPU and require identical results
    pub check_gpu_dp: bool,
    pub est: bool,
    pub has2d: bool,
    pub naa: i32,
    pub mat: Scoring,
    pub alnp: AlnParams,
    pub aa1_cutoff: f64,
    pub aas_cutoff: f64,
    pub aan_cutoff: f64,
    pub cluster_thd: f64,
    pub band_width: i32,
    pub global_identity: bool,
    pub short_coverage: f64,
    pub short_control: i32,
    pub long_coverage: f64,
    pub long_control: i32,
    pub min_control: i32,
    pub diff_cutoff: f64,
    pub diff_cutoff_aa: i32,
    pub diff_cutoff2: f64,
    pub diff_cutoff_aa2: i32,
    pub option_r: bool,
    pub cluster_best: bool,
}

impl Ctx {
    pub fn new(o: &Options) -> Ctx {
        let est = o.is_est;
        let c = o.cluster_thd;
        let mut aa1 = c;
        let mut aas = 1.0 - (1.0 - c) * 4.0;
        let mut aan = 1.0 - (1.0 - c) * o.naa as f64;
        if !est {
            // cal_aax_cutoff
            aa1 = c;
            aas = 1.0 - (1.0 - c) * 2.0;
            aan = 1.0 - (1.0 - c) * o.naa as f64;
            if o.tolerance != 0 {
                let mut idx = (c * 100.0) as i32 - NAA_STAT_START_PERCENT;
                if idx < 0 {
                    idx = 0;
                }
                let row = &NAA_STAT[(o.tolerance - 1) as usize][idx as usize];
                let d2 = row[3] as f64 / 100.0;
                let dn = row[(5 - o.naa) as usize] as f64 / 100.0;
                if d2 > aas {
                    aas = d2;
                }
                if dn > aan {
                    aan = dn;
                }
            }
        }
        let mat = if est {
            Scoring::nucleotide(o.gap, o.gap_ext, o.match_score, o.mismatch_score)
        } else {
            Scoring::protein()
        };
        let band_level = match std::env::var("CDHIT_FAST_BAND").as_deref() {
            Ok("rust") => -1,
            _ => crate::simd::c_level(),
        };
        Ctx {
            band_level,
            check_gpu_dp: std::env::var("CDHIT_FAST_GPU_DP_CHECK").is_ok(),
            est,
            has2d: o.has2d,
            naa: o.naa,
            mat,
            alnp: AlnParams {
                global_identity: o.global_identity,
                is_est: est,
                unmatch_len: o.unmatch_len,
                short_unmatch_per: o.short_unmatch_per,
                long_unmatch_per: o.long_unmatch_per,
            },
            aa1_cutoff: aa1,
            aas_cutoff: aas,
            aan_cutoff: aan,
            cluster_thd: c,
            band_width: o.band_width,
            global_identity: o.global_identity,
            short_coverage: o.short_coverage,
            short_control: o.short_control,
            long_coverage: o.long_coverage,
            long_control: o.long_control,
            min_control: o.min_control,
            diff_cutoff: o.diff_cutoff,
            diff_cutoff_aa: o.diff_cutoff_aa,
            diff_cutoff2: o.diff_cutoff2,
            diff_cutoff_aa2: o.diff_cutoff_aa2,
            option_r: est && o.option_r != 0,
            cluster_best: o.cluster_best,
        }
    }

    /// upper_bound_length_rep
    pub fn len_upper_bound(&self, len: i32) -> i32 {
        let mut ub: i32 = 99999999;
        let r1 = if self.diff_cutoff > self.long_coverage { self.diff_cutoff } else { self.long_coverage };
        let a2 = if self.diff_cutoff_aa < self.long_control { self.diff_cutoff_aa } else { self.long_control };
        if r1 > 0.0 {
            // C: (int)( ((float) len) / r1 ) with r1 double -> float promoted to double
            ub = ((len as f32) as f64 / r1) as i32;
        }
        if len.wrapping_add(a2) < ub {
            ub = len.wrapping_add(a2);
        }
        ub
    }

    /// int min_red = min * long_coverage - band_width; table skipped if len < min_red
    pub fn min_red(&self, table_min_len: i32) -> i32 {
        (table_min_len as f64 * self.long_coverage - self.band_width as f64) as i32
    }
}

/// Per-query thresholds (WorkingParam after ControlShortCoverage + ComputeRequiredBases).
#[derive(Clone, Copy, Debug)]
pub struct Req {
    #[allow(dead_code)]
    pub len: i32,
    pub aa1: i32,
    pub aas: i32,
    pub aan: i32,
    pub aln_cover_flag: bool,
    pub min_aln_len_s: i32,
    pub len_upper_bound: i32,
    pub len_lower_bound: i32,
}

impl Ctx {
    /// `table_min_len`: length of the last (shortest) representative of the table, if any.
    pub fn required(&self, len: i32, table_min_len: Option<i32>, skip: i32, len_lower_bound: i32) -> Req {
        let mut len_eff = len;
        if let Some(mn) = table_min_len {
            let mut min = mn;
            if min < len {
                if len as f64 * self.diff_cutoff2 > min as f64 {
                    min = (len as f64 * self.diff_cutoff2) as i32;
                }
                if (len - self.diff_cutoff_aa2) > min {
                    min = len - self.diff_cutoff_aa2;
                }
                len_eff = min;
            }
        }
        // ControlShortCoverage
        let mut aln_cover_flag = false;
        let mut min_aln_len_s = 0;
        if self.short_coverage > 0.0 || self.min_control > 0 {
            aln_cover_flag = true;
            min_aln_len_s = (len_eff as f64 * self.short_coverage) as i32;
            if len_eff - self.short_control > min_aln_len_s {
                min_aln_len_s = len_eff - self.short_control;
            }
            if self.min_control > min_aln_len_s {
                min_aln_len_s = self.min_control;
            }
        }
        if !self.global_identity {
            len_eff = min_aln_len_s;
        }
        // ComputeRequiredBases
        let ss = if self.est { 4 } else { 2 };
        let naa = self.naa;
        let le = len_eff as f64;
        let mut aa1 = (len_eff - ss) - (ss as f64 * ((1.0 - self.aa1_cutoff) * le).ceil()) as i32;
        if aa1 < 0 {
            aa1 = 0;
        }
        let mut aas = aa1;
        let mut aan = (len_eff - naa) - (naa as f64 * ((1.0 - self.aa1_cutoff) * le).ceil()) as i32;
        if aan < 0 {
            aan = 0;
        }
        let aa1_old = (self.aa1_cutoff * le) as i32 - ss + 1;
        let aas_old = (self.aas_cutoff * le) as i32;
        let aan_old = (self.aan_cutoff * le) as i32;
        let thd = self.cluster_thd;
        let rest = (len_eff - naa) as f64 / (len_eff as f64 * naa as f64);
        let thd0 = 1.0 - rest;
        let mut fnew = 0.0;
        let mut fold = 1.0;
        if thd > thd0 {
            fnew = (thd - thd0) / rest;
            fold = 1.0 - fnew;
        }
        aa1 = (fnew * aa1 as f64 + fold * aa1_old as f64) as i32;
        aas = (fnew * aas as f64 + fold * aas_old as f64) as i32;
        aan = (fnew * aan as f64 + fold * aan_old as f64) as i32;
        if self.est {
            aan -= skip;
            aas -= skip;
            aa1 -= skip;
            if aan <= 0 {
                aan = 1;
            }
            if aas <= 0 {
                aas = 1;
            }
            if aa1 <= 0 {
                aa1 = 1;
            }
        }
        Req {
            len,
            aa1,
            aas,
            aan,
            aln_cover_flag,
            min_aln_len_s,
            len_upper_bound: self.len_upper_bound(len),
            len_lower_bound,
        }
    }
}

/// A passing (query, representative) pair.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub ident: f32,
    /// position in the query's word list where the rep was first seen (candidate order)
    pub pos: u32,
    /// ordering id of the representative (cluster id, or provisional id in a window)
    pub ord: u32,
    pub minus: bool,
    pub cov: [i32; 4],
}

impl Hit {
    #[inline]
    pub fn key(&self) -> (u32, u32) {
        (self.pos, self.ord)
    }
}

trait Acc: Copy {
    const ZERO: Self;
    fn is_zero(self) -> bool;
    fn add_one(&mut self);
    fn add_u32(&mut self, v: u32);
    fn ge_u32(self, m: u32) -> bool;
}

impl Acc for u16 {
    const ZERO: u16 = 0;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn add_one(&mut self) {
        *self += 1;
    }
    #[inline(always)]
    fn add_u32(&mut self, v: u32) {
        *self += v as u16;
    }
    #[inline(always)]
    fn ge_u32(self, m: u32) -> bool {
        self as u32 >= m
    }
}

impl Acc for u32 {
    const ZERO: u32 = 0;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn add_one(&mut self) {
        *self += 1;
    }
    #[inline(always)]
    fn add_u32(&mut self, v: u32) {
        *self += v;
    }
    #[inline(always)]
    fn ge_u32(self, m: u32) -> bool {
        self >= m
    }
}

trait FastAcc: Copy {
    const ZERO: Self;
    const MAX_NO_SAT: u64;
    fn is_zero(self) -> bool;
    fn fast_inc(self) -> Self;
    fn sat_inc(self) -> Self;
    fn sat_add(self, c: u32) -> Self;
    fn as_u32(self) -> u32;
}

impl FastAcc for u8 {
    const ZERO: u8 = 0;
    const MAX_NO_SAT: u64 = 254;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn fast_inc(self) -> u8 {
        self.wrapping_add(1)
    }
    #[inline(always)]
    fn sat_inc(self) -> u8 {
        self.saturating_add(1)
    }
    #[inline(always)]
    fn sat_add(self, c: u32) -> u8 {
        self.saturating_add(c.min(255) as u8)
    }
    #[inline(always)]
    fn as_u32(self) -> u32 {
        self as u32
    }
}

impl FastAcc for u16 {
    const ZERO: u16 = 0;
    const MAX_NO_SAT: u64 = 65534;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn fast_inc(self) -> u16 {
        self.wrapping_add(1)
    }
    #[inline(always)]
    fn sat_inc(self) -> u16 {
        self.saturating_add(1)
    }
    #[inline(always)]
    fn sat_add(self, c: u32) -> u16 {
        self.saturating_add(c.min(65535) as u16)
    }
    #[inline(always)]
    fn as_u32(self) -> u32 {
        self as u32
    }
}

#[derive(Clone, Copy)]
pub struct QItem {
    pub j0: u32,
    pub w: u32,
    pub qc: u32,
    pub meta: WordMeta,
}

#[inline(always)]
fn upper_bound_rep(seg: &[u32], limit: u32) -> usize {
    let mut lo = 0usize;
    let mut hi = seg.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if (unsafe { *seg.get_unchecked(mid) } & REP_MASK) < limit {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Branchless lower-bound search for `target` rep id inside a strictly ascending posting slice.
#[inline(always)]
fn bsearch_rep(seg: &[u32], target: u32) -> Option<u32> {
    let mut base = 0usize;
    let mut size = seg.len();
    while size > 1 {
        let half = size >> 1;
        let mid = base + half;
        let v = unsafe { *seg.get_unchecked(mid) } & REP_MASK;
        if v <= target {
            base = mid;
        }
        size -= half;
    }
    let p = unsafe { *seg.get_unchecked(base) };
    if (p & REP_MASK) == target {
        Some(p)
    } else {
        None
    }
}

const INLINE_HEAD: u32 = u32::MAX - 1;

#[inline]
fn contains_rep<I: Index>(table: &I, meta: WordMeta, target: u32) -> bool {
    if meta.flen > 0 {
        let fseg = unsafe { std::slice::from_raw_parts(meta.fptr, meta.flen as usize) };
        let last_r = unsafe { *fseg.get_unchecked(meta.flen as usize - 1) } & REP_MASK;
        if target <= last_r {
            let first_r = unsafe { *fseg.get_unchecked(0) } & REP_MASK;
            return target >= first_r && bsearch_rep(fseg, target).is_some();
        }
    }
    if meta.head == INLINE_HEAD {
        return (meta.inline_p & REP_MASK) == target;
    }
    if meta.head != u32::MAX {
        let mut found = false;
        table.chain_blocks(meta.head, |seg| {
            let n = seg.len();
            if n == 0 {
                return true;
            }
            let first_r = unsafe { *seg.get_unchecked(0) } & REP_MASK;
            if target < first_r {
                return false;
            }
            let last_r = unsafe { *seg.get_unchecked(n - 1) } & REP_MASK;
            if target <= last_r {
                found = bsearch_rep(seg, target).is_some();
                return false;
            }
            true
        });
        return found;
    }
    false
}

/// Prune `active` reps that can no longer reach `m` and immediately settle any rep with
/// `cnt >= m` into `winners` (exact `first_j0` is recovered afterwards only for winners).
#[inline]
fn compact_active_reps<A: FastAcc>(
    active: &mut Vec<u32>,
    aptr: *mut A,
    winners: &mut Vec<u32>,
    m: u32,
    rem: u64,
) -> (u32, u32, u32, u32) {
    let mut write = 0usize;
    let mut max_cnt = 0u32;
    let mut min_cnt = u32::MAX;
    let mut min_r = u32::MAX;
    let mut max_r = 0u32;
    let len = active.len();
    for read in 0..len {
        if read + 8 < len {
            let pr = unsafe { *active.get_unchecked(read + 8) };
            crate::words::prefetch(unsafe { aptr.add(pr as usize) });
        }
        let r = unsafe { *active.get_unchecked(read) };
        let slot = unsafe { &mut *aptr.add(r as usize) };
        let c = slot.as_u32();
        if c >= m {
            *slot = A::ZERO;
            winners.push(r);
        } else if (c as u64) + rem < m as u64 {
            *slot = A::ZERO;
        } else {
            unsafe { *active.get_unchecked_mut(write) = r };
            write += 1;
            if c > max_cnt {
                max_cnt = c;
            }
            if c < min_cnt {
                min_cnt = c;
            }
            if r < min_r {
                min_r = r;
            }
            if r > max_r {
                max_r = r;
            }
        }
    }
    active.truncate(write);
    (max_cnt, min_cnt, min_r, max_r)
}

/// Exact rare-first prefix-filtered word counting using direct L2-resident saturating
/// accumulators (`u8` for `m <= 255`, `u16` for `m <= 65535`).
/// - Phase 1 (`rem >= m`): scans shortest posting lists first directly into `acc` with zero
///   indirect entry loads and zero `min_j0` tracking.
/// - Phase 2 (`rem < m`): settles any rep hitting `cnt >= m` immediately out of `active`,
///   prunes provably dead reps lazily only when `need > min_cnt || cur_max >= m`, and
///   intersects long lists via branchless binary search.
/// - Final: recovers exact `first_j0` ONLY for the tiny set of passing `winners` by probing
///   `orig_items` in ascending `j0` order (~1.5 probes/winner).
#[allow(clippy::too_many_arguments)]
fn count_rare_first_fast<A: FastAcc, I: Index>(
    acc: &mut Vec<A>,
    seen_reps: &mut Vec<u32>,
    winners: &mut Vec<u32>,
    qitems: &[QItem],
    orig_items: &[QItem],
    cands: &mut Vec<(u32, u32)>,
    table: &I,
    nreps: usize,
    m: u32,
    limit: u32,
    total_q: u64,
) -> u64 {
    if acc.len() < nreps {
        acc.resize(nreps, A::ZERO);
    }
    seen_reps.clear();
    winners.clear();
    cands.clear();
    let aptr = acc.as_mut_ptr();
    let nq = qitems.len();
    let mut rem = total_q;
    let mut npost = 0u64;

    let pf_init = nq.min(4);
    for it in &qitems[..pf_init] {
        table.prefetch_meta(it.meta);
    }

    // ---- Phase 1: `rem >= m`, shortest posting lists first into direct L2-resident `acc` ----
    let no_sat_p1 = total_q <= A::MAX_NO_SAT;
    let mut k = 0usize;
    while k < nq && rem >= m as u64 {
        if k + 4 < nq {
            table.prefetch_meta(qitems[k + 4].meta);
        }
        let it = qitems[k];
        let w = it.w;
        let qc = it.qc;

        let mut visit_p1 = |seg: &[u32]| -> bool {
            let n = seg.len();
            if n == 0 {
                return true;
            }
            let first_r = unsafe { *seg.get_unchecked(0) } & REP_MASK;
            if first_r >= limit {
                return false;
            }
            let last_r = unsafe { *seg.get_unchecked(n - 1) } & REP_MASK;
            let full = last_r < limit;
            let seg_n = if full { n } else { upper_bound_rep(seg, limit) };
            if seg_n == 0 {
                return false;
            }
            seen_reps.reserve(seg_n + 1);
            let mut slen = seen_reps.len();
            let sptr = seen_reps.as_mut_ptr();
            let pbase = seg.as_ptr();
            if qc == 1 {
                if no_sat_p1 {
                    for idx in 0..seg_n {
                        if idx + 10 < seg_n {
                            let pr = unsafe { *pbase.add(idx + 10) } & REP_MASK;
                            crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                        }
                        let r = unsafe { *pbase.add(idx) } & REP_MASK;
                        let a = unsafe { &mut *aptr.add(r as usize) };
                        let v = *a;
                        *a = v.fast_inc();
                        unsafe { *sptr.add(slen) = r };
                        slen += v.is_zero() as usize;
                    }
                } else {
                    for idx in 0..seg_n {
                        if idx + 10 < seg_n {
                            let pr = unsafe { *pbase.add(idx + 10) } & REP_MASK;
                            crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                        }
                        let r = unsafe { *pbase.add(idx) } & REP_MASK;
                        let a = unsafe { &mut *aptr.add(r as usize) };
                        let v = *a;
                        *a = v.sat_inc();
                        unsafe { *sptr.add(slen) = r };
                        slen += v.is_zero() as usize;
                    }
                }
            } else {
                for idx in 0..seg_n {
                    if idx + 10 < seg_n {
                        let pr = unsafe { *pbase.add(idx + 10) } & REP_MASK;
                        crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                    }
                    let p = unsafe { *pbase.add(idx) };
                    let r = p & REP_MASK;
                    let raw = p >> CNT_SHIFT;
                    let rc = if raw < CNT_OVERFLOW || qc <= CNT_OVERFLOW { raw } else { table.big_count(w, r) };
                    let c = if rc < qc { rc } else { qc };
                    let a = unsafe { &mut *aptr.add(r as usize) };
                    let v = *a;
                    *a = v.sat_add(c);
                    unsafe { *sptr.add(slen) = r };
                    slen += v.is_zero() as usize;
                }
            }
            unsafe { seen_reps.set_len(slen) };
            npost += seg_n as u64;
            full
        };

        if it.meta.flen > 0 {
            let fseg = unsafe { std::slice::from_raw_parts(it.meta.fptr, it.meta.flen as usize) };
            if visit_p1(fseg) {
                if it.meta.head == INLINE_HEAD {
                    let _ = visit_p1(&[it.meta.inline_p]);
                } else if it.meta.head != u32::MAX {
                    table.chain_blocks(it.meta.head, &mut visit_p1);
                }
            }
        } else if it.meta.head == INLINE_HEAD {
            let _ = visit_p1(&[it.meta.inline_p]);
        } else if it.meta.head != u32::MAX {
            table.chain_blocks(it.meta.head, &mut visit_p1);
        }

        rem -= qc as u64;
        k += 1;
    }

    // ---- Phase 2: `rem < m`, settle winners immediately and prune dead reps lazily ----
    if !seen_reps.is_empty() {
        let init_need = (m as u64).saturating_sub(rem);
        let p1_added = total_q - rem;
        let (mut cur_max, mut min_cnt, mut min_r, mut max_r, mut next_prune) = if init_need <= 1 && seen_reps.len() > 64 && p1_added < m as u64 {
            // Skip futile `need == 1` compaction pass (every active rep has 1 <= cnt < m so none
            // can win or be pruned yet); defer first compaction by 1 word to `need == 2`.
            (p1_added as u32, 1u32, 0u32, (nreps.saturating_sub(1)) as u32, 2u64)
        } else {
            let (cm, mc, lo, hi) = compact_active_reps(seen_reps, aptr, winners, m, rem);
            (cm, mc, lo, hi, (init_need + 1).max(mc as u64 + 1))
        };

        while k < nq && !seen_reps.is_empty() {
            if (cur_max as u64) + rem < m as u64 {
                break;
            }
            let need = (m as u64).saturating_sub(rem);
            if cur_max >= m || (need > min_cnt as u64 && (seen_reps.len() <= 32 || need >= next_prune)) {
                let (nm, mc, lo, hi) = compact_active_reps(seen_reps, aptr, winners, m, rem);
                cur_max = nm;
                min_cnt = mc;
                min_r = lo;
                max_r = hi;
                if seen_reps.is_empty() || (cur_max as u64) + rem < m as u64 {
                    break;
                }
                let step = (need >> 1).max(2);
                next_prune = (need + step).max(min_cnt as u64 + 1);
            }
            if k + 2 < nq && seen_reps.len() > 32 {
                table.prefetch_meta(qitems[k + 2].meta);
            }
            let it = qitems[k];
            let w = it.w;
            let qc = it.qc;

            let mut visit_p2 = |seg: &[u32]| -> bool {
                let n = seg.len();
                if n == 0 {
                    return true;
                }
                let first_r = unsafe { *seg.get_unchecked(0) } & REP_MASK;
                if first_r > max_r {
                    return false;
                }
                let last_r = unsafe { *seg.get_unchecked(n - 1) } & REP_MASK;
                if last_r < min_r {
                    return true;
                }
                let active_n = seen_reps.len();
                if active_n * 14 < n {
                    for &r in seen_reps.iter() {
                        if r < first_r || r > last_r {
                            continue;
                        }
                        if let Some(p) = bsearch_rep(seg, r) {
                            let a = unsafe { &mut *aptr.add(r as usize) };
                            let nv = if qc == 1 {
                                a.sat_inc()
                            } else {
                                let raw = p >> CNT_SHIFT;
                                let rc = if raw < CNT_OVERFLOW || qc <= CNT_OVERFLOW { raw } else { table.big_count(w, r) };
                                a.sat_add(if rc < qc { rc } else { qc })
                            };
                            *a = nv;
                            let v32 = nv.as_u32();
                            if v32 > cur_max {
                                cur_max = v32;
                            }
                        }
                    }
                    npost += active_n as u64;
                } else {
                    let start = if first_r < min_r { upper_bound_rep(seg, min_r) } else { 0 };
                    let end = if last_r > max_r { upper_bound_rep(seg, max_r + 1) } else { n };
                    if start < end {
                        let pbase = unsafe { seg.as_ptr().add(start) };
                        let seg_n = end - start;
                        if qc == 1 {
                            for idx in 0..seg_n {
                                if idx + 8 < seg_n {
                                    let pr = unsafe { *pbase.add(idx + 8) } & REP_MASK;
                                    crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                                }
                                let r = unsafe { *pbase.add(idx) } & REP_MASK;
                                let a = unsafe { &mut *aptr.add(r as usize) };
                                let v = *a;
                                if !v.is_zero() {
                                    let nv = v.sat_inc();
                                    *a = nv;
                                    let v32 = nv.as_u32();
                                    if v32 > cur_max {
                                        cur_max = v32;
                                    }
                                }
                            }
                        } else {
                            for idx in 0..seg_n {
                                if idx + 8 < seg_n {
                                    let pr = unsafe { *pbase.add(idx + 8) } & REP_MASK;
                                    crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                                }
                                let p = unsafe { *pbase.add(idx) };
                                let r = p & REP_MASK;
                                let a = unsafe { &mut *aptr.add(r as usize) };
                                let v = *a;
                                if !v.is_zero() {
                                    let raw = p >> CNT_SHIFT;
                                    let rc = if raw < CNT_OVERFLOW || qc <= CNT_OVERFLOW { raw } else { table.big_count(w, r) };
                                    let nv = v.sat_add(if rc < qc { rc } else { qc });
                                    *a = nv;
                                    let v32 = nv.as_u32();
                                    if v32 > cur_max {
                                        cur_max = v32;
                                    }
                                }
                            }
                        }
                        npost += seg_n as u64;
                    }
                }
                last_r < max_r
            };

            if it.meta.flen > 0 {
                let fseg = unsafe { std::slice::from_raw_parts(it.meta.fptr, it.meta.flen as usize) };
                if visit_p2(fseg) {
                    if it.meta.head == INLINE_HEAD {
                        let _ = visit_p2(&[it.meta.inline_p]);
                    } else if it.meta.head != u32::MAX {
                        table.chain_blocks(it.meta.head, &mut visit_p2);
                    }
                }
            } else if it.meta.head == INLINE_HEAD {
                let _ = visit_p2(&[it.meta.inline_p]);
            } else if it.meta.head != u32::MAX {
                table.chain_blocks(it.meta.head, &mut visit_p2);
            }

            rem -= qc as u64;
            k += 1;
        }

        for &r in seen_reps.iter() {
            let a = unsafe { &mut *aptr.add(r as usize) };
            if a.as_u32() >= m {
                winners.push(r);
            }
            *a = A::ZERO;
        }
        seen_reps.clear();
    }

    // Recover exact smallest query word position `first_j0` only for passing winners.
    for &r in winners.iter() {
        for it in orig_items.iter() {
            if contains_rep(table, it.meta, r) {
                cands.push((r, it.j0));
                break;
            }
        }
    }
    if cands.len() > 1 {
        cands.sort_unstable_by_key(|&(r, pos)| (pos, r));
    }
    npost
}

#[allow(clippy::too_many_arguments)]
fn count_with_acc<A: Acc, I: Index>(
    acc: &mut Vec<A>,
    seen: &mut Vec<(u32, u32)>,
    qw: &[(u32, u32, u32)],
    heads: &[u64],
    cands: &mut Vec<(u32, u32)>,
    table: &I,
    nreps: usize,
    aan_no: i32,
    min: i32,
    limit: u32,
    class: Option<&[u8]>,
) -> u64 {
    if acc.len() < nreps {
        acc.resize(nreps, A::ZERO);
    }
    seen.clear();
    let mut npost = 0u64;
    let m = min.max(0) as u32;
    for (k, &(j0, w, qc)) in qw.iter().enumerate() {
        let h = heads[k];
        if h == u64::MAX {
            continue;
        }
        let rest = aan_no - j0 as i32 + 1;
        let can_add = rest >= min;
        if !can_add && seen.is_empty() {
            break;
        }
        // Only check dead-class skip if `class` is provided and `can_add`.
        table.chain(h, |seg| {
            let n = seg.len();
            if n == 0 {
                return true;
            }
            let first_r = unsafe { *seg.get_unchecked(0) } & REP_MASK;
            if first_r >= limit {
                return false;
            }
            let last_r = unsafe { *seg.get_unchecked(n - 1) } & REP_MASK;
            let full = last_r < limit;
            // Exact binary search cut when `limit` falls inside a long segment (avoiding per-item `r >= limit` check).
            let seg_n = if full {
                n
            } else {
                let mut lo = 0usize;
                let mut hi = n;
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    if (unsafe { *seg.get_unchecked(mid) } & REP_MASK) < limit {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                lo
            };
            if seg_n == 0 {
                return false;
            }
            if can_add {
                seen.reserve(seg_n);
                let mut slen = seen.len();
                let sptr = seen.as_mut_ptr();
                if qc == 1 {
                    let aptr = acc.as_mut_ptr();
                    let pbase = seg.as_ptr();
                    // Tight branch-minimized loop with 8-ahead prefetching into L1/L2!
                    for idx in 0..seg_n {
                        if idx + 8 < seg_n {
                            let pr = unsafe { *pbase.add(idx + 8) } & REP_MASK;
                            crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                        }
                        let r = unsafe { *pbase.add(idx) } & REP_MASK;
                        let a = unsafe { &mut *aptr.add(r as usize) };
                        let was_zero = a.is_zero();
                        a.add_one();
                        if was_zero {
                            unsafe { *sptr.add(slen) = (r, j0) };
                            slen += 1;
                        }
                    }
                } else {
                    let aptr = acc.as_mut_ptr();
                    let pbase = seg.as_ptr();
                    for idx in 0..seg_n {
                        if idx + 8 < seg_n {
                            let pr = unsafe { *pbase.add(idx + 8) } & REP_MASK;
                            crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                        }
                        let p = unsafe { *pbase.add(idx) };
                        let r = p & REP_MASK;
                        let raw = p >> CNT_SHIFT;
                        let rc = if raw < CNT_OVERFLOW || qc <= CNT_OVERFLOW { raw } else { table.big_count(w, r) };
                        let c = if rc < qc { rc } else { qc };
                        let a = unsafe { &mut *aptr.add(r as usize) };
                        let was_zero = a.is_zero();
                        a.add_u32(c);
                        if was_zero {
                            unsafe { *sptr.add(slen) = (r, j0) };
                            slen += 1;
                        }
                    }
                }
                unsafe { seen.set_len(slen) };
            } else {
                // `can_add == false`: only existing `seen` reps can reach `min`!
                // If `seen` is small, we can skip long segments? No, checking `seg` is O(|seg|).
                // Wait: what if `rest` is tight? Any rep `r` with `acc[r] == 0` stays 0.
                let aptr = acc.as_mut_ptr();
                let pbase = seg.as_ptr();
                if qc == 1 {
                    for idx in 0..seg_n {
                        if idx + 8 < seg_n {
                            let pr = unsafe { *pbase.add(idx + 8) } & REP_MASK;
                            crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                        }
                        let r = unsafe { *pbase.add(idx) } & REP_MASK;
                        let a = unsafe { &mut *aptr.add(r as usize) };
                        if !a.is_zero() {
                            a.add_one();
                        }
                    }
                } else {
                    for idx in 0..seg_n {
                        if idx + 8 < seg_n {
                            let pr = unsafe { *pbase.add(idx + 8) } & REP_MASK;
                            crate::words::prefetch(unsafe { aptr.add(pr as usize) });
                        }
                        let p = unsafe { *pbase.add(idx) };
                        let r = p & REP_MASK;
                        let a = unsafe { &mut *aptr.add(r as usize) };
                        if !a.is_zero() {
                            let raw = p >> CNT_SHIFT;
                            let rc = if raw < CNT_OVERFLOW || qc <= CNT_OVERFLOW { raw } else { table.big_count(w, r) };
                            a.add_u32(if rc < qc { rc } else { qc });
                        }
                    }
                }
            }
            npost += seg_n as u64;
            full
        });
    }
    cands.clear();
    let _ = class;
    let aptr = acc.as_mut_ptr();
    for &(r, p) in seen.iter() {
        let a = unsafe { &mut *aptr.add(r as usize) };
        if a.ge_u32(m) {
            cands.push((r, p));
        }
        *a = A::ZERO;
    }
    npost
}

/// Per-thread scratch.
pub struct Worker {
    pub enc: Encoder,
    pub acc8: Vec<u8>,
    pub acc16: Vec<u16>,
    pub acc32: Vec<u32>,
    pub seen: Vec<(u32, u32)>,
    pub seen_reps: Vec<u32>,
    pub winners: Vec<u32>,
    pub qitems: Vec<QItem>,
    pub orig_qitems: Vec<QItem>,
    pub aap: QueryAap,
    pub aap_c: QueryAap,
    pub aap_ready: bool,
    pub aapc_ready: bool,
    pub sc: Scratch,
    pub comp_seq: Vec<u8>,
    pub comp_codes: Vec<i32>,
    pub cands: Vec<(u32, u32)>,
    pub qwords: Vec<(u32, u32, u32)>,
    pub heads: Vec<u64>,
    pub stats: Stats,
    /// precomputed candidate lists (forward, reverse) from the GPU, consumed by `count`
    pub pre: [Vec<(u32, u32)>; 2],
    pub pre_on: bool,
    pub pre_i: usize,
    pub dq: crate::dense::DenseQuery,
    /// GPU diag_test results aligned with `pre` (per strand)
    pub pre_diag: [Vec<Pre>; 2],
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub queries: u64,
    pub postings: u64,
    pub cands: u64,
    pub diag: u64,
    pub aligns: u64,
    pub cells: u64,
    /// alignments taken from the GPU, and how many of those were re-checked on the CPU
    pub gpu_aligned: u64,
    pub checked: u64,
}

impl Stats {
    pub fn add(&mut self, o: &Stats) {
        self.queries += o.queries;
        self.postings += o.postings;
        self.cands += o.cands;
        self.diag += o.diag;
        self.aligns += o.aligns;
        self.cells += o.cells;
        self.gpu_aligned += o.gpu_aligned;
        self.checked += o.checked;
    }
}

impl Worker {
    pub fn new(naa: usize, est: bool) -> Worker {
        Worker {
            enc: Encoder::new(naa, est),
            acc8: Vec::new(),
            acc16: Vec::new(),
            acc32: Vec::new(),
            seen: Vec::new(),
            seen_reps: Vec::new(),
            winners: Vec::new(),
            qitems: Vec::new(),
            orig_qitems: Vec::new(),
            aap: QueryAap::new(est),
            aap_c: QueryAap::new(est),
            aap_ready: false,
            aapc_ready: false,
            sc: Scratch::new(),
            comp_seq: Vec::new(),
            comp_codes: Vec::new(),
            cands: Vec::new(),
            qwords: Vec::new(),
            heads: Vec::new(),
            pre: [Vec::new(), Vec::new()],
            pre_on: false,
            pre_i: 0,
            dq: Default::default(),
            pre_diag: [Vec::new(), Vec::new()],
            stats: Stats::default(),
        }
    }

    /// Start a new query: invalidate cached per-query data.
    #[inline]
    pub fn pre_diag_at(&self, strand: usize, ci: usize) -> Option<Pre> {
        self.pre_diag[strand].get(ci).copied()
    }

    pub fn begin(&mut self) {
        self.aap_ready = false;
        self.aapc_ready = false;
        self.stats.queries += 1;
    }

    /// CountWords: fills `self.cands` with (local rep, first position) for reps whose shared
    /// word count reaches `min`, in CD-HIT's candidate order. Only reps with local index
    /// `< limit` are considered (postings are in ascending local index).
    pub fn count<I: Index>(&mut self, table: &I, nreps: usize, codes: &[i32], counts: &[u32], min: i32, limit: u32) {
        if self.pre_on {
            let i = self.pre_i;
            self.pre_i += 1;
            std::mem::swap(&mut self.cands, &mut self.pre[i]);
            self.pre[i].clear();
            self.stats.cands += self.cands.len() as u64;
            return;
        }
        let aan_no = codes.len() as i32;
        if nreps == 0 || limit == 0 {
            self.cands.clear();
            return;
        }
        // stage 1: collect distinct valid words (sliding 8-ahead prefetch runs in stage 2 so
        // hundreds of prefetches don't overflow L1/LFBs before the first read)
        let qw = &mut self.qwords;
        qw.clear();
        for (j0, (&w, &qc)) in codes.iter().zip(counts.iter()).enumerate() {
            if qc == 0 || w < 0 {
                continue;
            }
            qw.push((j0 as u32, w as u32, qc));
        }
        // Fast exact rare-first prefix-filtered path for normal queries (2 <= min <= 65535, >2 words).
        if (2..=u16::MAX as i32).contains(&min) && qw.len() > 2 {
            let orig = &mut self.orig_qitems;
            orig.clear();
            let mut total_q = 0u64;
            let qn = qw.len();
            let pf_init = qn.min(8);
            for &(_, w, _) in &qw[..pf_init] {
                table.prefetch_head(w as usize);
            }
            for idx in 0..qn {
                if idx + 8 < qn {
                    table.prefetch_head(qw[idx + 8].1 as usize);
                }
                let (j0, w, qc) = qw[idx];
                if let Some(meta) = table.word_meta(w as usize) {
                    orig.push(QItem { j0, w, qc, meta });
                    total_q += qc as u64;
                }
            }
            let m = min as u32;
            if total_q < m as u64 {
                orig.clear();
                self.cands.clear();
                return;
            }
            let qitems = &mut self.qitems;
            qitems.clear();
            qitems.extend_from_slice(orig);
            qitems.sort_unstable_by_key(|it| (it.meta.est_len, it.j0));
            let npost = if m <= u8::MAX as u32 {
                count_rare_first_fast(
                    &mut self.acc8,
                    &mut self.seen_reps,
                    &mut self.winners,
                    qitems,
                    orig,
                    &mut self.cands,
                    table,
                    nreps,
                    m,
                    limit,
                    total_q,
                )
            } else {
                count_rare_first_fast(
                    &mut self.acc16,
                    &mut self.seen_reps,
                    &mut self.winners,
                    qitems,
                    orig,
                    &mut self.cands,
                    table,
                    nreps,
                    m,
                    limit,
                    total_q,
                )
            };
            qitems.clear();
            orig.clear();
            self.stats.postings += npost;
            self.stats.cands += self.cands.len() as u64;
            return;
        }
        // stage 2 (fallback for min <= 1, tiny queries, or >= 65535 seen reps in Phase 1)
        let heads = &mut self.heads;
        heads.clear();
        for &(_, w, _) in qw.iter() {
            let h = table.head(w as usize);
            if h != u64::MAX {
                table.prefetch_body(h);
            }
            heads.push(h);
        }
        let npost = if codes.len() <= u16::MAX as usize {
            count_with_acc(&mut self.acc16, &mut self.seen, &self.qwords, &self.heads, &mut self.cands, table, nreps, aan_no, min, limit, None)
        } else {
            count_with_acc(&mut self.acc32, &mut self.seen, &self.qwords, &self.heads, &mut self.cands, table, nreps, aan_no, min, limit, None)
        };
        self.stats.postings += npost;
        self.stats.cands += self.cands.len() as u64;
    }

    /// Evaluate one pair. `comp`: query is the reverse complement (nucleotides).
    #[allow(clippy::too_many_arguments)]
    pub fn eval(&mut self, ctx: &Ctx, req: &Req, q: &[u8], rep: &[u8], comp: bool, pd: Option<Pre>) -> Option<(f32, [i32; 4])> {
        let len = q.len() as i32;
        let len2 = rep.len() as i32;
        if len2 > req.len_upper_bound {
            return None;
        }
        if ctx.has2d && len2 < req.len_lower_bound {
            return None;
        }
        let mut min_aln_len_l = 0;
        if req.aln_cover_flag {
            min_aln_len_l = (len2 as f64 * ctx.long_coverage) as i32;
            if len2 - ctx.long_control > min_aln_len_l {
                min_aln_len_l = len2 - ctx.long_control;
            }
            if ctx.min_control > min_aln_len_l {
                min_aln_len_l = ctx.min_control;
            }
        }
        self.stats.diag += 1;
        let d = match pd {
            Some(p) if p[0] != i32::MIN && !ctx.check_gpu_dp => DiagOut { best_sum: p[0], band_left: p[1], band_center: p[2], band_right: p[3] },
            _ => {
                let qs: &[u8] = if comp { &self.comp_seq } else { q };
                if comp {
                    if !self.aapc_ready {
                        self.aap_c.compute(qs, ctx.est);
                        self.aapc_ready = true;
                    }
                } else if !self.aap_ready {
                    self.aap.compute(qs, ctx.est);
                    self.aap_ready = true;
                }
                let aap = if comp { &self.aap_c } else { &self.aap };
                let bw1 = if ctx.band_width < len + len2 - 2 { ctx.band_width } else { len + len2 - 2 };
                diag_test(ctx.est, rep, len, aap, &mut self.sc, bw1, req.aa1, ctx.cluster_thd, req.aas)
            }
        };
        if let (true, Some(p)) = (ctx.check_gpu_dp, pd) {
            if p[0] != i32::MIN {
                let c = [d.best_sum, d.band_left, d.band_center, d.band_right];
                assert_eq!(c, [p[0], p[1], p[2], p[3]], "GPU diag_test differs: len {} {}", len, len2);
            }
        }
        if d.best_sum < req.aas {
            return None;
        }
        self.stats.aligns += 1;
        self.stats.cells += (len as u64) * ((d.band_right - d.band_left + 1).max(0) as u64);
        let qs: &[u8] = if comp { &self.comp_seq } else { q };
        if let (true, Some(p)) = (ctx.check_gpu_dp, pd) {
            if p[4] != 0 {
                let c = band_align(qs, rep, &ctx.mat, &ctx.alnp, d.band_left, d.band_center, d.band_right, &mut self.sc);
                let c = c.map(|a| (a.iden_no, a.alnln, a.info));
                let g = (p[4] == 1).then(|| (p[5], p[6], [p[7], p[8], p[9], p[10], p[11]]));
                assert_eq!(c, g, "GPU alignment differs: len {} {} band {:?}", len, len2, &p[..4]);
                self.stats.checked += 1;
            }
        }
        if matches!(pd, Some(p) if p[4] != 0) {
            self.stats.gpu_aligned += 1;
        }
        let mut aln = match pd {
            Some(p) if p[4] == 1 => AlnOut { iden_no: p[5], alnln: p[6], info: [p[7], p[8], p[9], p[10], p[11]] },
            Some(p) if p[4] == 2 => return None,
            _ if ctx.band_level < 0 => band_align(qs, rep, &ctx.mat, &ctx.alnp, d.band_left, d.band_center, d.band_right, &mut self.sc)?,
            _ => band_align_c(ctx.band_level, qs, rep, &ctx.mat, &ctx.alnp, d.band_left, d.band_center, d.band_right, &mut self.sc)?,
        };
        if aln.iden_no < req.aa1 {
            return None;
        }
        if comp {
            aln.info[0] = len - aln.info[0] - 1;
            aln.info[1] = len - aln.info[1] - 1;
        }
        let mut lens = len;
        if ctx.has2d && len > len2 {
            lens = len2;
        }
        let len_eff1 = if !ctx.global_identity { aln.alnln } else { lens - aln.info[4] };
        let tiden = aln.iden_no as f32 / len_eff1 as f32;
        if (tiden as f64) < ctx.cluster_thd {
            return None;
        }
        if req.aln_cover_flag {
            if aln.info[3] - aln.info[2] + 1 < min_aln_len_l {
                return None;
            }
            let s = if comp { aln.info[0] - aln.info[1] + 1 } else { aln.info[1] - aln.info[0] + 1 };
            if s < req.min_aln_len_s {
                return None;
            }
        }
        Some((tiden, [aln.info[0] + 1, aln.info[1] + 1, aln.info[2] + 1, aln.info[3] + 1]))
    }

    /// Prepare reverse-complement query data (nucleotides).
    pub fn prep_comp(&mut self, q: &[u8], codes: &[i32], naa: usize) {
        const C: [u8; 6] = [3, 2, 1, 0, 4, 5];
        self.comp_seq.clear();
        self.comp_seq.extend(q.iter().rev().map(|&b| C[b as usize]));
        self.comp_codes.clear();
        self.comp_codes.extend(codes.iter().map(|&w| if w < 0 { w } else { comp_word(w, naa) }));
    }
}

/// Host-side copy of a GPU survivor: best_sum, band left / center / right (best_sum ==
/// i32::MIN: diag_test not run), alignment status (0 = align here, 1 = aligned, 2 =
/// rejected), iden_no, alnln, info[5].
pub type Pre = [i32; 12];

/// What one table contributes for one query.
#[derive(Clone, Debug, Default)]
pub struct TableRes {
    /// AA g0: first pass; AA g1 / EST g1: best; EST g0: first forward pass
    pub a: Option<Hit>,
    /// EST g0: first reverse pass (any representative)
    pub r_any: Option<Hit>,
    /// EST g0: first reverse pass with ord < a.ord
    pub r_lt: Option<Hit>,
    /// every passing pair (window mode)
    pub all: Vec<Hit>,
    /// unevaluated (ord, pos) candidates after the first passing PENDING hit in -g 0 single-strand mode
    pub deferred: Vec<(u32, u32)>,
}

#[inline]
pub fn better_g1_aa(h: &Hit, cur: &Option<Hit>) -> bool {
    match cur {
        None => true,
        Some(c) => h.ident > c.ident || (h.ident == c.ident && h.key() < c.key()),
    }
}

#[inline]
pub fn better_g1_est(h: &Hit, cur: &Option<Hit>) -> bool {
    match cur {
        None => true,
        Some(c) => {
            h.ident > c.ident
                || (h.ident == c.ident && (h.ord < c.ord || (h.ord == c.ord && !h.minus && c.minus)))
        }
    }
}

/// CheckOneEST with -g 1 against an identity from an earlier table (whose cluster id is
/// always smaller than any representative of the current table).
#[inline]
pub fn est_ok(ident: f32, ident0: f32) -> bool {
    ident >= ident0 && ((ident - ident0) as f64).abs() >= 1e-9
}

pub struct Query<'a> {
    pub seq: &'a [u8],
    pub wl: WordSlice<'a>,
    pub req: Req,
    /// identity already reached in earlier tables (g1)
    pub ident0: f32,
}

pub const DEAD: u8 = 0;
pub const PRE: u8 = 1;
pub const PENDING: u8 = 2;

/// Scan one table. `reps(local) -> (seq slice, ord, class)`; class DEAD entries are skipped,
/// PRE entries are settled representatives (CD-HIT order rules apply), PENDING entries are
/// earlier sequences of the current window whose fate is decided later: every passing
/// pending pair that could still matter is collected in `all`. Only local ids `< limit` are
/// considered.
pub fn scan_table<'s, F, I: Index>(w: &mut Worker, ctx: &Ctx, q: &Query, table: &I, nreps: usize, limit: u32, reps: F) -> TableRes
where
    F: Fn(u32) -> (&'s [u8], u32, u8),
{
    scan_table_bounded(w, ctx, q, table, nreps, limit, u32::MAX, reps)
}

/// Like [`scan_table`], but in `-g 0` single-strand mode stops scanning as soon as candidate
/// `pos >= max_pos` (used by Phase-2b cluster-steal recheck when Phase 1 already matched at
/// `max_pos`).
#[allow(clippy::too_many_arguments)]
pub fn scan_table_bounded<'s, F, I: Index>(
    w: &mut Worker,
    ctx: &Ctx,
    q: &Query,
    table: &I,
    nreps: usize,
    limit: u32,
    max_pos: u32,
    reps: F,
) -> TableRes
where
    F: Fn(u32) -> (&'s [u8], u32, u8),
{
    let mut res = TableRes::default();
    let g1 = ctx.cluster_best;
    let defer_pend = !g1 && !ctx.option_r && w.pre_diag[0].is_empty();
    let stop_pos = if !g1 && !ctx.option_r { max_pos } else { u32::MAX };
    w.count(table, nreps, q.wl.codes, q.wl.counts, q.req.aan, limit);
    let cands = std::mem::take(&mut w.cands);
    let mut best_eval_ord = u32::MAX;
    for (ci, &(r, pos)) in cands.iter().enumerate() {
        if pos >= stop_pos {
            break;
        }
        let (rs, ord, class) = reps(r);
        if class == DEAD {
            continue;
        }
        if best_eval_ord != u32::MAX && ord >= best_eval_ord {
            res.deferred.push((ord, pos));
            continue;
        }
        let pd = w.pre_diag_at(0, ci);
        if let Some((ident, cov)) = w.eval(ctx, &q.req, q.seq, rs, false, pd) {
            let h = Hit { ident, pos, ord, minus: false, cov };
            if class == PENDING {
                res.all.push(h);
                if defer_pend {
                    best_eval_ord = ord;
                }
                continue;
            }
            if !g1 {
                res.a = Some(h);
                break;
            }
            let ok = if ctx.est { est_ok(ident, q.ident0) } else { ident > q.ident0 };
            if !ok {
                continue;
            }
            let better = if ctx.est { better_g1_est(&h, &res.a) } else { better_g1_aa(&h, &res.a) };
            if better {
                res.a = Some(h);
            }
        }
    }
    w.cands = cands;
    if !ctx.option_r {
        return res;
    }
    // reverse strand
    w.prep_comp(q.seq, q.wl.codes, ctx.naa as usize);
    let comp_codes = std::mem::take(&mut w.comp_codes);
    w.count(table, nreps, &comp_codes, q.wl.counts, q.req.aan, limit);
    w.comp_codes = comp_codes;
    let cands = std::mem::take(&mut w.cands);
    for (ci, &(r, pos)) in cands.iter().enumerate() {
        let (rs, ord, class) = reps(r);
        if class == DEAD {
            continue;
        }
        if !g1 {
            let need_any = res.r_any.is_none();
            let need_lt = res.a.is_some() && res.r_lt.is_none();
            if class == PENDING {
                // window reverse hits only matter before the first settled reverse pass
                if !need_any {
                    continue;
                }
            } else {
                if !need_any && !need_lt {
                    break;
                }
                if !need_any && ord >= res.a.as_ref().unwrap().ord {
                    continue;
                }
            }
        }
        let pd = w.pre_diag_at(1, ci);
        if let Some((ident, cov)) = w.eval(ctx, &q.req, q.seq, rs, true, pd) {
            let h = Hit { ident, pos, ord, minus: true, cov };
            if class == PENDING {
                res.all.push(h);
                continue;
            }
            if !g1 {
                if res.r_any.is_none() {
                    res.r_any = Some(h);
                }
                if let Some(a) = &res.a {
                    if res.r_lt.is_none() && ord < a.ord {
                        res.r_lt = Some(h);
                    }
                }
                continue;
            }
            if est_ok(ident, q.ident0) && better_g1_est(&h, &res.a) {
                res.a = Some(h);
            }
        }
    }
    w.cands = cands;
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::words::{WordList, WordTable};

    #[test]
    fn count_preserves_exact_multiplicity_above_255() {
        let mut wt = WordTable::new(1024);
        // Rep 0 has 300 copies of word 42; rep 1 has 260 copies of word 42.
        let r0 = WordList { codes: vec![42], counts: vec![300], skip: 0 };
        let r1 = WordList { codes: vec![42], counts: vec![260], skip: 0 };
        wt.add(0, &r0);
        wt.add(1, &r1);
        wt.compact(&[0, 1], 2);

        let mut w = Worker::new(5, false);
        // Query with 280 copies of word 42 and threshold 270: only rep 0 (min=280) passes;
        // rep 1 (min=260) must be rejected, proving counts above 255 are exact.
        let mut qcodes = vec![42i32; 280];
        let mut qcounts = vec![0u32; 280];
        qcounts[0] = 280;
        w.count(&wt, 2, &qcodes, &qcounts, 270, u32::MAX);
        assert_eq!(w.cands, vec![(0, 0)]);

        // Lower threshold to 260: both rep 0 and rep 1 pass.
        w.count(&wt, 2, &qcodes, &qcounts, 260, u32::MAX);
        assert_eq!(w.cands, vec![(0, 0), (1, 0)]);
        qcodes.clear();
    }

    #[test]
    fn rare_first_count_matches_direct_across_edges() {
        let mut wt = WordTable::new(4096);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_u32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 32) as u32
        };
        let nreps = 200usize;
        // Build mix of frozen (0..120) and chained (120..200) reps with skewed Zipf hub words (0..8) and rare words (8..400).
        let mut rep_words: Vec<Vec<(u32, u32)>> = Vec::new();
        for r in 0..nreps {
            let mut codes = Vec::new();
            let mut counts = Vec::new();
            let mut m = std::collections::BTreeMap::<i32, u32>::new();
            for _ in 0..40 {
                let w = if next_u32() % 3 == 0 {
                    (next_u32() % 8) as i32
                } else {
                    (8 + next_u32() % 350) as i32
                };
                *m.entry(w).or_insert(0) += 1;
            }
            let mut pairs = Vec::new();
            for (w, c) in m {
                codes.push(w);
                counts.push(c);
                for _ in 1..c {
                    codes.push(w);
                    counts.push(0);
                }
                pairs.push((w as u32, c));
            }
            let wl = WordList { codes, counts, skip: 0 };
            wt.add(r as u32, &wl);
            rep_words.push(pairs);
            if r == 119 {
                let id: Vec<u32> = (0..120).collect();
                wt.compact(&id, 2);
            }
        }
        let mut w = Worker::new(5, false);
        for qidx in 0..40 {
            let mut m = std::collections::BTreeMap::<i32, u32>::new();
            // Mix queries that resemble an existing rep + random queries + empty words (400..450).
            if qidx % 2 == 0 {
                for &(ww, cc) in &rep_words[(qidx * 3) % nreps] {
                    if next_u32() % 5 != 0 {
                        *m.entry(ww as i32).or_insert(0) += cc;
                    }
                }
            }
            for _ in 0..15 {
                let ww = (next_u32() % 450) as i32;
                *m.entry(ww).or_insert(0) += 1;
            }
            let mut codes = Vec::new();
            let mut counts = Vec::new();
            for (ww, cc) in m {
                codes.push(ww);
                counts.push(cc);
                for _ in 1..cc {
                    codes.push(ww);
                    counts.push(0);
                }
            }
            for &min in &[0i32, 1, 2, 5, 12, 25, 45] {
                for &limit in &[50u32, 120, 160, u32::MAX] {
                    // Brute-force reference
                    let mut exp: Vec<(u32, u32)> = Vec::new();
                    for (r, rw) in rep_words.iter().enumerate() {
                        if (r as u32) >= limit {
                            break;
                        }
                        let mut tot = 0u32;
                        let mut first_j0 = u32::MAX;
                        for (j0, (&qc_w, &qc)) in codes.iter().zip(counts.iter()).enumerate() {
                            if qc == 0 || qc_w < 0 {
                                continue;
                            }
                            if let Ok(idx) = rw.binary_search_by_key(&(qc_w as u32), |x| x.0) {
                                tot += qc.min(rw[idx].1);
                                if (j0 as u32) < first_j0 {
                                    first_j0 = j0 as u32;
                                }
                            }
                        }
                        if first_j0 != u32::MAX && tot >= min.max(0) as u32 {
                            exp.push((r as u32, first_j0));
                        }
                    }
                    exp.sort_unstable_by_key(|&(r, pos)| (pos, r));

                    w.count(&wt, nreps, &codes, &counts, min, limit);
                    assert_eq!(w.cands, exp, "mismatch qidx={qidx} min={min} limit={limit}");
                    assert!(w.acc8.iter().all(|&x| x == 0), "acc8 leaked non-zero entry");
                    assert!(w.acc16.iter().all(|&x| x == 0), "acc16 leaked non-zero entry");
                }
            }
        }
    }
}
