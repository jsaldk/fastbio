//! One query against one table of representatives: word counting (CountWords), candidate
//! ordering, and per-pair evaluation (diag test + banded alignment + identity/coverage rules).
//! Evaluation of a pair never depends on clustering state, so pairs can be evaluated in any
//! order and on any device; the clustering engine then applies CD-HIT's ordering rules.

use crate::align::{band_align, band_align_c, diag_test, AlnOut, AlnParams, DiagOut, QueryAap, Scoring, Scratch};
use crate::naa_stat::{NAA_STAT, NAA_STAT_START_PERCENT};
use crate::options::Options;
use crate::words::{comp_word, Encoder, Index, WordList};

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

/// Per-thread scratch.
pub struct Worker {
    pub enc: Encoder,
    pub acc: Vec<u32>,
    pub seen: Vec<(u32, u32)>,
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
            acc: Vec::new(),
            seen: Vec::new(),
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
        if self.acc.len() < nreps {
            self.acc.resize(nreps, 0);
        }
        self.seen.clear();
        let aan_no = codes.len() as i32;
        // stage 1: distinct valid words, prefetch their table heads
        let qw = &mut self.qwords;
        qw.clear();
        for (j0, (&w, &qc)) in codes.iter().zip(counts.iter()).enumerate() {
            if qc == 0 || w < 0 {
                continue;
            }
            table.prefetch_head(w as usize);
            qw.push((j0 as u32, w as u32, qc));
        }
        // stage 2: read heads, prefetch first blocks
        let heads = &mut self.heads;
        heads.clear();
        for &(_, w, _) in qw.iter() {
            let h = table.head(w as usize);
            if h != u64::MAX {
                table.prefetch_body(h);
            }
            heads.push(h);
        }
        let acc = &mut self.acc;
        let seen = &mut self.seen;
        let mut npost = 0u64;
        for (k, &(j0, _, qc)) in qw.iter().enumerate() {
            let h = heads[k];
            if h == u64::MAX {
                continue;
            }
            let rest = aan_no - j0 as i32 + 1;
            let can_add = rest >= min;
            if !can_add && seen.is_empty() {
                break;
            }
            table.chain(h, |seg| {
                let n = seg.len() / 2;
                if n == 0 {
                    return true;
                }
                let first_r = unsafe { *seg.get_unchecked(0) };
                if first_r >= limit {
                    return false;
                }
                let last_r = unsafe { *seg.get_unchecked(2 * (n - 1)) };
                let full = last_r < limit;
                let mut cnt = 0u64;
                if can_add {
                    seen.reserve(n);
                    let mut slen = seen.len();
                    let sptr = seen.as_mut_ptr();
                    if qc == 1 {
                        if full {
                            for idx in 0..n {
                                if idx + 4 < n {
                                    crate::words::prefetch(unsafe { acc.as_ptr().add(*seg.get_unchecked(2 * (idx + 4)) as usize) });
                                }
                                let r = unsafe { *seg.get_unchecked(2 * idx) };
                                let a = unsafe { acc.get_unchecked_mut(r as usize) };
                                if *a == 0 {
                                    unsafe { *sptr.add(slen) = (r, j0) };
                                    slen += 1;
                                }
                                *a += 1;
                            }
                            unsafe { seen.set_len(slen) };
                            cnt = n as u64;
                        } else {
                            for idx in 0..n {
                                let r = unsafe { *seg.get_unchecked(2 * idx) };
                                if r >= limit {
                                    unsafe { seen.set_len(slen) };
                                    npost += cnt;
                                    return false;
                                }
                                cnt += 1;
                                let a = unsafe { acc.get_unchecked_mut(r as usize) };
                                if *a == 0 {
                                    unsafe { *sptr.add(slen) = (r, j0) };
                                    slen += 1;
                                }
                                *a += 1;
                            }
                            unsafe { seen.set_len(slen) };
                        }
                    } else if full {
                        for idx in 0..n {
                            let r = unsafe { *seg.get_unchecked(2 * idx) };
                            let rc = unsafe { *seg.get_unchecked(2 * idx + 1) };
                            let c = if rc < qc { rc } else { qc };
                            let a = unsafe { acc.get_unchecked_mut(r as usize) };
                            if *a == 0 {
                                unsafe { *sptr.add(slen) = (r, j0) };
                                slen += 1;
                            }
                            *a += c;
                        }
                        unsafe { seen.set_len(slen) };
                        cnt = n as u64;
                    } else {
                        for idx in 0..n {
                            let r = unsafe { *seg.get_unchecked(2 * idx) };
                            if r >= limit {
                                unsafe { seen.set_len(slen) };
                                npost += cnt;
                                return false;
                            }
                            cnt += 1;
                            let rc = unsafe { *seg.get_unchecked(2 * idx + 1) };
                            let c = if rc < qc { rc } else { qc };
                            let a = unsafe { acc.get_unchecked_mut(r as usize) };
                            if *a == 0 {
                                unsafe { *sptr.add(slen) = (r, j0) };
                                slen += 1;
                            }
                            *a += c;
                        }
                        unsafe { seen.set_len(slen) };
                    }
                } else if qc == 1 {
                    if full {
                        for idx in 0..n {
                            let r = unsafe { *seg.get_unchecked(2 * idx) };
                            let a = unsafe { acc.get_unchecked_mut(r as usize) };
                            if *a != 0 {
                                *a += 1;
                            }
                        }
                        cnt = n as u64;
                    } else {
                        for idx in 0..n {
                            let r = unsafe { *seg.get_unchecked(2 * idx) };
                            if r >= limit {
                                npost += cnt;
                                return false;
                            }
                            cnt += 1;
                            let a = unsafe { acc.get_unchecked_mut(r as usize) };
                            if *a != 0 {
                                *a += 1;
                            }
                        }
                    }
                } else if full {
                    for idx in 0..n {
                        let r = unsafe { *seg.get_unchecked(2 * idx) };
                        let a = unsafe { acc.get_unchecked_mut(r as usize) };
                        if *a != 0 {
                            let rc = unsafe { *seg.get_unchecked(2 * idx + 1) };
                            *a += if rc < qc { rc } else { qc };
                        }
                    }
                    cnt = n as u64;
                } else {
                    for idx in 0..n {
                        let r = unsafe { *seg.get_unchecked(2 * idx) };
                        if r >= limit {
                            npost += cnt;
                            return false;
                        }
                        cnt += 1;
                        let a = unsafe { acc.get_unchecked_mut(r as usize) };
                        if *a != 0 {
                            let rc = unsafe { *seg.get_unchecked(2 * idx + 1) };
                            *a += if rc < qc { rc } else { qc };
                        }
                    }
                }
                npost += cnt;
                true
            });
        }
        self.stats.postings += npost;
        self.cands.clear();
        let m = min.max(0) as u32;
        for &(r, p) in seen.iter() {
            let a = unsafe { acc.get_unchecked_mut(r as usize) };
            if *a >= m {
                self.cands.push((r, p));
            }
            *a = 0;
        }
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
    pub wl: &'a WordList,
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
    let mut res = TableRes::default();
    let g1 = ctx.cluster_best;
    w.count(table, nreps, &q.wl.codes, &q.wl.counts, q.req.aan, limit);
    let cands = std::mem::take(&mut w.cands);
    for (ci, &(r, pos)) in cands.iter().enumerate() {
        let (rs, ord, class) = reps(r);
        if class == DEAD {
            continue;
        }
        let pd = w.pre_diag_at(0, ci);
        if let Some((ident, cov)) = w.eval(ctx, &q.req, q.seq, rs, false, pd) {
            let h = Hit { ident, pos, ord, minus: false, cov };
            if class == PENDING {
                res.all.push(h);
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
    w.prep_comp(q.seq, &q.wl.codes, ctx.naa as usize);
    let comp_codes = std::mem::take(&mut w.comp_codes);
    w.count(table, nreps, &comp_codes, &q.wl.counts, q.req.aan, limit);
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
