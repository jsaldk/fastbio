//! Structure prefilters on the 3Di alphabet:
//! - Mode 0: Spaced 3Di k-mer prefilter (similar k-mers + double-hit diagonal + ungapped diag score).
//! - Mode 1: Exhaustive striped 8-bit 3Di ungapped diagonal prefilter (AVX-512 / AVX2 / CUDA 13/12).
//! - Mode 2: Exhaustive all-vs-all (subject only to length-coverage feasibility).

use crate::fsdb::StructDb;
use crate::matrix::{SubMatrix, ALPH};
use crate::util::{detect_isa, effective_threads, par_for, par_map, Isa, SendPtr};
use std::cell::UnsafeCell;
use std::cmp::Ordering;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering as AOrd};
use std::sync::{Mutex, OnceLock};

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T: Send> Sync for SyncCell<T> {}
impl<T> SyncCell<T> {
    #[inline]
    fn new(v: T) -> Self {
        SyncCell(UnsafeCell::new(v))
    }
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut(&self) -> &mut T {
        &mut *self.0.get()
    }
    #[inline]
    unsafe fn get_ref(&self) -> &T {
        &*self.0.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefHit {
    pub target: u32,
    pub score: i32,
    pub diag: i32,
}

#[derive(Clone, Debug)]
pub struct PrefParams {
    pub mode: u8, // 0 = kmer, 1 = ungapped, 2 = exhaustive
    pub sensitivity: f32,
    pub kmer_size: usize,
    pub spaced_kmer: bool,
    pub exact_kmer: bool,
    pub diag_score: bool,
    pub comp_bias_corr: bool,
    pub comp_bias_corr_scale: f32,
    pub min_ungapped_score: i32,
    pub max_seqs: usize,
    pub cov: f32,
    pub cov_mode: u8,
    pub threads: usize,
    pub device: String, // "auto" | "cpu" | "gpu"
    pub same_db: bool,
}

#[inline]
pub fn can_be_covered(cov_thr: f32, cov_mode: u8, ql: f32, tl: f32) -> bool {
    if cov_thr <= 0.0 {
        return true;
    }
    match cov_mode {
        0 => ql / tl >= cov_thr && tl / ql >= cov_thr,
        1 => tl / ql >= cov_thr,
        2 => ql / tl >= cov_thr,
        3 => tl / ql >= cov_thr && tl / ql <= 1.0,
        4 => ql / tl >= cov_thr && ql / tl <= 1.0,
        5 => tl.min(ql) / tl.max(ql) >= cov_thr,
        _ => true,
    }
}

#[inline]
pub fn cmp_pref_hits(a: &PrefHit, b: &PrefHit) -> Ordering {
    b.score.abs().cmp(&a.score.abs()).then(a.target.cmp(&b.target))
}

pub fn finish_hits(mut v: Vec<PrefHit>, max_seqs: usize) -> Vec<PrefHit> {
    if v.len() > max_seqs {
        if max_seqs == 0 {
            v.clear();
            return v;
        }
        v.select_nth_unstable_by(max_seqs - 1, cmp_pref_hits);
        v.truncate(max_seqs);
    }
    v.sort_unstable_by(cmp_pref_hits);
    v
}

// ==================== Ungapped 3Di Prefilter (AVX-512 / AVX2 / Scalar) ====================

extern "C" {
    fn fs_ungapped_profile_avx2(lin: *const u8, len: i32, bias: u8, out: *mut u8);
    fn fs_ungapped_score_avx2(prof: *const u8, len: i32, bias: u8, t: *const u8, tlen: i32, work: *mut u8) -> i32;
    fn fs_ungapped_profile_avx512(lin: *const u8, len: i32, bias: u8, out: *mut u8);
    fn fs_ungapped_score_avx512(prof: *const u8, len: i32, bias: u8, t: *const u8, tlen: i32, work: *mut u8) -> i32;
}

pub struct UngappedProfile {
    pub len: usize,
    pub bias: u8,
    pub cap: u8,
    pub lin: Vec<u8>,
}

impl UngappedProfile {
    pub fn new(q_ss: &[u8], m: &SubMatrix, comp_bias_corr: bool, comp_bias_scale: f32) -> UngappedProfile {
        let len = q_ss.len();
        let mut cb = vec![0i8; len];
        let mut comp_min = 0i32;
        if comp_bias_corr && len > 0 {
            let mut tmp = Vec::with_capacity(len);
            // Scale 3Di composition bias mildly (0.15) so all-alpha V-rich helices remain positively scored.
            m.local_bias_correction(q_ss, &mut tmp, comp_bias_scale * 0.15);
            for i in 0..len {
                let v = tmp[i].round().clamp(-16.0, 16.0) as i8;
                cb[i] = v;
                comp_min = comp_min.min(v as i32);
            }
        }
        let mut mat_min = 0i32;
        for a in 0..ALPH {
            for b in 0..ALPH {
                mat_min = mat_min.min(m.sub[a][b] as i32);
            }
        }
        let bias = (mat_min.abs() + comp_min.abs()).min(127);
        let mut lin = vec![0u8; ALPH * len];
        for r in 0..ALPH {
            let row = &m.sub[r];
            for i in 0..len {
                let v = (row[q_ss[i] as usize] as i32 + cb[i] as i32 + bias).clamp(0, 255);
                lin[r * len + i] = v as u8;
            }
        }
        UngappedProfile {
            len,
            bias: bias as u8,
            cap: (255 - bias) as u8,
            lin,
        }
    }
}

pub fn ungapped_score_scalar(p: &UngappedProfile, t: &[u8], h: &mut Vec<u8>) -> i32 {
    let l = p.len;
    h.clear();
    h.resize(l, 0);
    let bias = p.bias as i32;
    let mut smax = 0i32;
    for &r in t {
        let row = &p.lin[r as usize * l..(r as usize + 1) * l];
        for i in (0..l).rev() {
            let prev = if i == 0 { 0 } else { h[i - 1] as i32 };
            let s = ((prev + row[i] as i32).min(255) - bias).max(0);
            h[i] = s as u8;
            smax = smax.max(s);
        }
    }
    smax
}

pub struct UngappedScorer<'a> {
    isa: Isa,
    p: &'a UngappedProfile,
    striped: Vec<u8>,
    work: Vec<u8>,
}

impl<'a> UngappedScorer<'a> {
    pub fn new(p: &'a UngappedProfile, isa: Isa) -> UngappedScorer<'a> {
        let lanes = match isa {
            Isa::Avx512 => 64,
            Isa::Avx2 => 32,
            Isa::Scalar => 0,
        };
        let mut striped = Vec::new();
        let mut work = Vec::new();
        if lanes > 0 && p.len > 0 {
            let w = p.len.div_ceil(lanes).max(1);
            striped = vec![0u8; ALPH * w * lanes + 64];
            work = vec![0u8; 2 * w * lanes + 64];
            unsafe {
                match isa {
                    Isa::Avx512 => fs_ungapped_profile_avx512(p.lin.as_ptr(), p.len as i32, p.bias, striped.as_mut_ptr()),
                    Isa::Avx2 => fs_ungapped_profile_avx2(p.lin.as_ptr(), p.len as i32, p.bias, striped.as_mut_ptr()),
                    Isa::Scalar => unreachable!(),
                }
            }
        }
        UngappedScorer { isa, p, striped, work }
    }

    #[inline]
    pub fn score(&mut self, t: &[u8]) -> i32 {
        if self.p.len == 0 || t.is_empty() {
            return 0;
        }
        unsafe {
            match self.isa {
                Isa::Avx512 => fs_ungapped_score_avx512(
                    self.striped.as_ptr(),
                    self.p.len as i32,
                    self.p.bias,
                    t.as_ptr(),
                    t.len() as i32,
                    self.work.as_mut_ptr(),
                ),
                Isa::Avx2 => fs_ungapped_score_avx2(
                    self.striped.as_ptr(),
                    self.p.len as i32,
                    self.p.bias,
                    t.as_ptr(),
                    t.len() as i32,
                    self.work.as_mut_ptr(),
                ),
                Isa::Scalar => ungapped_score_scalar(self.p, t, &mut self.work),
            }
        }
    }
}

pub fn ungapped_prefilter_cpu(q: &StructDb, t: &StructDb, p: &PrefParams) -> Vec<Vec<PrefHit>> {
    let m = SubMatrix::mat3di(2.0);
    let isa = detect_isa();
    let nq = q.n();
    let nt = t.n();
    let threads = effective_threads(p.threads);
    let want = threads * 4;
    let nblocks = if nq >= want || nt == 0 {
        1
    } else {
        want.div_ceil(nq.max(1)).min(nt.div_ceil(256)).max(1)
    };
    let bsize = nt.div_ceil(nblocks).max(1);
    let tasks = nq * nblocks;
    let part: Vec<Vec<PrefHit>> = par_map(tasks, threads, 1, |_, task| {
        let qi = task / nblocks;
        let b = task % nblocks;
        let qss = q.ss(qi);
        let prof = UngappedProfile::new(qss, &m, p.comp_bias_corr, p.comp_bias_corr_scale);
        let mut sc = UngappedScorer::new(&prof, isa);
        let ql = qss.len() as f32;
        let mut hits = Vec::new();
        let tend = ((b + 1) * bsize).min(nt);
        for ti in b * bsize..tend {
            let tl = t.len[ti];
            if !can_be_covered(p.cov, p.cov_mode, ql, tl as f32) {
                continue;
            }
            let score = sc.score(t.ss(ti));
            let ident = p.same_db && qi == ti;
            if ident || score > p.min_ungapped_score {
                hits.push(PrefHit {
                    target: ti as u32,
                    score: if ident { score.max(255) } else { score },
                    diag: 0,
                });
                if hits.len() >= 4 * p.max_seqs.max(64) {
                    hits = finish_hits(hits, p.max_seqs);
                }
            }
        }
        finish_hits(hits, p.max_seqs)
    });
    let mut out = Vec::with_capacity(nq);
    let mut it = part.into_iter();
    for _ in 0..nq {
        let mut v = Vec::new();
        for _ in 0..nblocks {
            v.extend(it.next().unwrap());
        }
        out.push(finish_hits(v, p.max_seqs));
    }
    out
}

// ==================== Spaced 3Di K-mer Prefilter (Mode 0) ====================

const SEED_ALPH: usize = 20;

fn kmer_pattern(k: usize, spaced: bool) -> (Vec<usize>, usize) {
    let pat: &[u8] = match (k, spaced) {
        (5, true) => &[1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1],
        (6, true) => &[1, 1, 0, 1, 0, 1, 0, 0, 1, 1],
        (7, true) => &[1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1],
        (5..=7, false) => &[1, 1, 1, 1, 1, 1, 1][..k],
        _ => &[1, 1, 0, 1, 0, 1, 0, 0, 1, 1],
    };
    let pos: Vec<usize> = pat.iter().enumerate().filter(|(_, &b)| b == 1).map(|(i, _)| i).collect();
    (pos, pat.len())
}

#[inline]
fn pow20(e: usize) -> usize {
    SEED_ALPH.pow(e as u32)
}

#[inline]
fn kmer_index(kmer: &[u8]) -> usize {
    let mut idx = 0usize;
    let mut p = 1usize;
    for &c in kmer {
        idx += c as usize * p;
        p *= SEED_ALPH;
    }
    idx
}

const EXT_MIN_SCORE: i16 = -6;

/// Pre-sorted per-letter rows of the 3Di substitution matrix (1.6 KiB total)
/// for lazy branch-and-bound k-mer expansion.
struct SortedSub {
    row_max: [i16; SEED_ALPH],
    sorted: [[(i16, u8); SEED_ALPH]; SEED_ALPH],
}

impl SortedSub {
    fn new(m: &SubMatrix) -> SortedSub {
        let mut row_max = [i16::MIN; SEED_ALPH];
        let mut sorted = [[(0i16, 0u8); SEED_ALPH]; SEED_ALPH];
        for a in 0..SEED_ALPH {
            let mut row = [(0i16, 0u8); SEED_ALPH];
            for (b, slot) in row.iter_mut().enumerate() {
                *slot = (m.sub[a][b], b as u8);
            }
            row.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
            row_max[a] = row[0].0;
            sorted[a] = row;
        }
        SortedSub { row_max, sorted }
    }

    #[inline]
    fn max_score3(&self, kidx: usize) -> i16 {
        let a0 = kidx % SEED_ALPH;
        let t = kidx / SEED_ALPH;
        let a1 = t % SEED_ALPH;
        let a2 = t / SEED_ALPH;
        self.row_max[a0] + self.row_max[a1] + self.row_max[a2]
    }

    fn build_row3(&self, kidx: usize, min_score: i16) -> ExtRow {
        let a0 = kidx % SEED_ALPH;
        let t = kidx / SEED_ALPH;
        let a1 = t % SEED_ALPH;
        let a2 = t / SEED_ALPH;
        let r0 = &self.sorted[a0];
        let r1 = &self.sorted[a1];
        let r2 = &self.sorted[a2];
        let m12 = self.row_max[a1] + self.row_max[a2];
        let m2 = self.row_max[a2];
        let eff_min = min_score.max(EXT_MIN_SCORE);
        let max_s = self.row_max[a0] + m12;
        if max_s < eff_min {
            return ExtRow {
                score: Vec::new(),
                index: Vec::new(),
            };
        }
        let mut pairs: Vec<(i16, u16)> = Vec::with_capacity(256);
        for &(s0, b0) in r0 {
            if s0 + m12 < eff_min {
                break;
            }
            let b0u = b0 as usize;
            for &(s1, b1) in r1 {
                let s01 = s0 + s1;
                if s01 + m2 < eff_min {
                    break;
                }
                let idx01 = b0u + b1 as usize * SEED_ALPH;
                for &(s2, b2) in r2 {
                    let s = s01 + s2;
                    if s < eff_min {
                        break;
                    }
                    pairs.push((s, (idx01 + b2 as usize * (SEED_ALPH * SEED_ALPH)) as u16));
                }
            }
        }
        let mut sc = vec![0i16; pairs.len()];
        let mut ix = vec![0u16; pairs.len()];
        if !pairs.is_empty() {
            let mut hi = eff_min;
            for &(s, _) in &pairs {
                if s > hi {
                    hi = s;
                }
            }
            let span_s = (hi - eff_min) as usize + 1;
            let mut cnt = vec![0u32; span_s];
            for &(s, _) in &pairs {
                cnt[(hi - s) as usize] += 1;
            }
            let mut acc = 0u32;
            for c in &mut cnt {
                let v = *c;
                *c = acc;
                acc += v;
            }
            for &(s, i) in &pairs {
                let b = (hi - s) as usize;
                let p = cnt[b] as usize;
                cnt[b] = (p + 1) as u32;
                sc[p] = s;
                ix[p] = i;
            }
            let mut start = 0usize;
            for &end_u in &cnt {
                let end = end_u as usize;
                if end > start + 1 {
                    ix[start..end].sort_unstable();
                }
                start = end;
            }
        }
        ExtRow {
            score: sc,
            index: ix,
        }
    }
}

struct ExtRow {
    score: Vec<i16>,
    index: Vec<u16>,
}

/// Shared lazy per-3-mer expansion cache (built on first access per touched 3-mer down to
/// `EXT_MIN_SCORE`; concurrent cold first access to the same 3-mer waits in `OnceLock::get_or_init`,
/// after which reads are shared read-only across worker threads and cascade steps).
struct ExtCache3 {
    sub: SortedSub,
    rows: Box<[OnceLock<ExtRow>]>,
}

impl ExtCache3 {
    fn new(m: &SubMatrix) -> Self {
        let n = pow20(3);
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(OnceLock::new());
        }
        Self {
            sub: SortedSub::new(m),
            rows: v.into_boxed_slice(),
        }
    }

    #[inline]
    fn max_score3(&self, kidx: usize) -> i16 {
        self.sub.max_score3(kidx)
    }

    #[inline]
    fn row(&self, kidx: usize) -> &ExtRow {
        self.rows[kidx].get_or_init(|| self.sub.build_row3(kidx, EXT_MIN_SCORE))
    }
}

/// Compact extended 2-mer matrix (400 x 400 max, < 0.6 MiB).
struct ExtMatrix2 {
    off: Vec<u32>,
    score: Vec<i16>,
    index: Vec<u16>,
}

impl ExtMatrix2 {
    fn new(m: &SubMatrix, min_score: i16) -> ExtMatrix2 {
        let n = pow20(2);
        let mut row_max = [i16::MIN; SEED_ALPH];
        for (a, rm) in row_max.iter_mut().enumerate() {
            let mut mx = i16::MIN;
            for &v in &m.sub[a][..SEED_ALPH] {
                mx = mx.max(v);
            }
            *rm = mx;
        }
        let mut off = Vec::with_capacity(n + 1);
        let mut score = Vec::new();
        let mut index = Vec::new();
        off.push(0u32);
        let mut pairs: Vec<(i16, u16)> = Vec::with_capacity(256);
        for row in 0..n {
            let a0 = row % SEED_ALPH;
            let a1 = row / SEED_ALPH;
            let r0 = &m.sub[a0];
            let r1 = &m.sub[a1];
            let m1 = row_max[a1];
            pairs.clear();
            for (b0, &s0) in r0.iter().enumerate().take(SEED_ALPH) {
                if s0 + m1 < min_score {
                    continue;
                }
                for (b1, &s1) in r1.iter().enumerate().take(SEED_ALPH) {
                    let s = s0 + s1;
                    if s >= min_score {
                        pairs.push((s, (b0 + b1 * SEED_ALPH) as u16));
                    }
                }
            }
            pairs.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
            for &(s, i) in &pairs {
                score.push(s);
                index.push(i);
            }
            off.push(score.len() as u32);
        }
        ExtMatrix2 { off, score, index }
    }

    #[inline]
    fn row(&self, idx: usize) -> (&[i16], &[u16]) {
        let a = self.off[idx] as usize;
        let b = self.off[idx + 1] as usize;
        (&self.score[a..b], &self.index[a..b])
    }

    #[inline]
    fn max_score(&self, idx: usize) -> i16 {
        let a = self.off[idx] as usize;
        let b = self.off[idx + 1] as usize;
        if a < b { self.score[a] } else { i16::MIN / 4 }
    }
}

struct KmerGen<'a> {
    steps: Vec<usize>,
    three: &'a ExtCache3,
    two: &'a ExtMatrix2,
    a: Vec<(i16, usize)>,
    b: Vec<(i16, usize)>,
    out: Vec<usize>,
}

impl<'a> KmerGen<'a> {
    fn new(k: usize, three: &'a ExtCache3, two: &'a ExtMatrix2) -> KmerGen<'a> {
        let t = k / 3;
        let mut steps: Vec<usize> = match k % 3 {
            0 => vec![3; t],
            1 => {
                let mut v = vec![3; t - 1];
                v.push(2);
                v.push(2);
                v
            }
            _ => {
                let mut v = vec![3; t];
                v.push(2);
                v
            }
        };
        steps.reverse();
        KmerGen {
            steps,
            three,
            two,
            a: Vec::new(),
            b: Vec::new(),
            out: Vec::new(),
        }
    }

    fn generate(&mut self, kmer: &[u8], threshold: i16, max_list: usize) {
        let ns = self.steps.len();
        let mut kidx = [0usize; 8];
        let mut mult = [0usize; 8];
        let mut highest = [0i16; 8];
        let mut rest = [0i16; 8];
        let mut before = 0;
        for (s, &d) in self.steps.iter().enumerate() {
            kidx[s] = kmer_index(&kmer[before..before + d]);
            mult[s] = pow20(before);
            highest[s] = if d == 3 {
                self.three.max_score3(kidx[s])
            } else {
                self.two.max_score(kidx[s])
            };
            before += d;
        }
        rest[ns - 1] = 0;
        for s in (1..ns).rev() {
            rest[s - 1] = highest[s].wrapping_add(rest[s]);
        }
        let mut cutoff1 = threshold.wrapping_sub(rest[0]);
        let (s0, i0) = if self.steps[0] == 3 {
            let r = self.three.row(kidx[0]);
            (r.score.as_slice(), r.index.as_slice())
        } else {
            self.two.row(kidx[0])
        };
        self.a.clear();
        for p in 0..s0.len() {
            if s0[p] < cutoff1 {
                break;
            }
            self.a.push((s0[p], i0[p] as usize));
        }
        for s in 0..ns - 1 {
            let pr = rest[s + 1];
            let pw = mult[s + 1];
            let (ns_, ni) = if self.steps[s + 1] == 3 {
                let r = self.three.row(kidx[s + 1]);
                (r.score.as_slice(), r.index.as_slice())
            } else {
                self.two.row(kidx[s + 1])
            };
            self.b.clear();
            'outer: for &(si, ki) in &self.a {
                if si < cutoff1 {
                    break;
                }
                let cutoff2 = (threshold as i32 - si as i32 - pr as i32) as i16;
                for j in 0..ns_.len() {
                    if self.b.len() >= max_list || ns_[j] < cutoff2 {
                        break;
                    }
                    self.b.push((si.wrapping_add(ns_[j]), ki + ni[j] as usize * pw));
                }
                if self.b.len() >= max_list {
                    break 'outer;
                }
            }
            std::mem::swap(&mut self.a, &mut self.b);
            cutoff1 = -1000;
        }
        self.out.clear();
        self.out.extend(self.a.iter().map(|&(_, k)| k));
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C, packed)]
struct KmerEntry {
    seq: u32,
    pos: u16,
}

/// Relative-to-self 3Di k-mer score threshold so low-diagonal states (e.g. alpha-helix 'V')
/// still generate sensitive similar k-mers without exploding high-diagonal states ('D'/'L').
#[inline]
fn kmer_threshold_3di(sensitivity: f32, k: usize, self_score: i32) -> i32 {
    let s = sensitivity.clamp(1.0, 12.0) as f64;
    let abs_cap = match k {
        5 => (84.0 - 3.8 * s).round().max(24.0) as i32,
        6 => (96.0 - 4.2 * s).round().max(38.0) as i32,
        7 => (114.0 - 4.8 * s).round().max(48.0) as i32,
        _ => (96.0 - 4.2 * s).round().max(38.0) as i32,
    };
    // Fractional retention of self-score: at s=9.5 keep ~55%, at s=4.0 keep ~78%, at s=1.0 keep ~92%
    let frac = (0.96 - 0.043 * s).clamp(0.50, 0.95);
    let rel_thr = ((self_score as f64) * frac).round() as i32;
    abs_cap.min(rel_thr).max(8)
}

/// Extract unique `(km << 16 | smallest_pos)` per target using an L1 open-addressing hash table
/// instead of O(L log L) sorting. Ascending `start` order guarantees the exact smallest `pos`
/// per distinct k-mer (identical to `sort_unstable(); dedup_by_key(|e| e.0)`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn target_kmers_packed_dedup(
    seq: &[u8],
    raw: &[u8],
    pat: &[usize],
    span: usize,
    seen_km: &mut Vec<u32>,
    seen_gen: &mut Vec<u16>,
    gen_id: &mut u16,
    out: &mut Vec<u64>,
) {
    out.clear();
    let slen = seq.len();
    if slen < span {
        return;
    }
    let last = (slen - span).min(u16::MAX as usize);
    let n_pos = last + 1;
    let want_cap = (n_pos * 2).next_power_of_two().max(512);
    if seen_km.len() < want_cap {
        seen_km.resize(want_cap, 0);
        seen_gen.resize(want_cap, 0);
    }
    let mask = want_cap - 1;
    *gen_id = gen_id.wrapping_add(1);
    if *gen_id == 0 {
        seen_gen.fill(0);
        *gen_id = 1;
    }
    let cur_gen = *gen_id;
    let km_ptr = seen_km.as_mut_ptr();
    let gen_ptr = seen_gen.as_mut_ptr();

    if pat.len() == 6 {
        let (p0, p1, p2, p3, p4, p5) = (pat[0], pat[1], pat[2], pat[3], pat[4], pat[5]);
        for start in 0..=last {
            unsafe {
                let c0 = *seq.get_unchecked(start + p0);
                let c1 = *seq.get_unchecked(start + p1);
                let c2 = *seq.get_unchecked(start + p2);
                let c3 = *seq.get_unchecked(start + p3);
                let c4 = *seq.get_unchecked(start + p4);
                let c5 = *seq.get_unchecked(start + p5);
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5) >= SEED_ALPH as u8 {
                    continue;
                }
                if (*raw.get_unchecked(start + p0)).is_ascii_lowercase()
                    || (*raw.get_unchecked(start + p1)).is_ascii_lowercase()
                    || (*raw.get_unchecked(start + p2)).is_ascii_lowercase()
                    || (*raw.get_unchecked(start + p3)).is_ascii_lowercase()
                    || (*raw.get_unchecked(start + p4)).is_ascii_lowercase()
                    || (*raw.get_unchecked(start + p5)).is_ascii_lowercase()
                {
                    continue;
                }
                let km = (c0 as u32)
                    + 20 * ((c1 as u32)
                        + 20 * ((c2 as u32)
                            + 20 * ((c3 as u32) + 20 * ((c4 as u32) + 20 * (c5 as u32)))));
                let mut slot = ((km.wrapping_mul(0x9E37_79B1)) >> 16) as usize & mask;
                loop {
                    let g = *gen_ptr.add(slot);
                    if g != cur_gen {
                        *gen_ptr.add(slot) = cur_gen;
                        *km_ptr.add(slot) = km;
                        out.push(((km as u64) << 16) | (start as u16 as u64));
                        break;
                    }
                    if *km_ptr.add(slot) == km {
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
    } else {
        let mut kmer = [0u8; 8];
        for start in 0..=last {
            let mut skip = false;
            for (d, &p) in pat.iter().enumerate() {
                let c = seq[start + p];
                let r = raw[start + p];
                if c >= SEED_ALPH as u8 || r.is_ascii_lowercase() {
                    skip = true;
                    break;
                }
                kmer[d] = c;
            }
            if skip {
                continue;
            }
            let km = kmer_index(&kmer[..pat.len()]) as u32;
            let mut slot = ((km.wrapping_mul(0x9E37_79B1)) >> 16) as usize & mask;
            unsafe {
                loop {
                    let g = *gen_ptr.add(slot);
                    if g != cur_gen {
                        *gen_ptr.add(slot) = cur_gen;
                        *km_ptr.add(slot) = km;
                        out.push(((km as u64) << 16) | (start as u16 as u64));
                        break;
                    }
                    if *km_ptr.add(slot) == km {
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
    }
}

fn target_kmers(seq: &[u8], raw: &[u8], pat: &[usize], span: usize, out: &mut Vec<(u32, u16)>) {
    out.clear();
    if seq.len() < span {
        return;
    }
    let last = (seq.len() - span).min(u16::MAX as usize);
    let mut kmer = [0u8; 8];
    for start in 0..=last {
        let mut skip = false;
        for (d, &p) in pat.iter().enumerate() {
            let c = seq[start + p];
            let r = raw[start + p];
            // exclude X and lower-case masked positions from k-mer seeds
            if c >= SEED_ALPH as u8 || r.is_ascii_lowercase() {
                skip = true;
                break;
            }
            kmer[d] = c;
        }
        if !skip {
            out.push((kmer_index(&kmer[..pat.len()]) as u32, start as u16));
        }
    }
    out.sort_unstable();
    out.dedup_by_key(|e| e.0);
}

#[inline]
fn diag_ungapped_score(prof: &[i8], qlen: usize, t: &[u8], diag: i32) -> i32 {
    let tlen = t.len() as i32;
    let (qs, ts, len) = if diag >= 0 {
        let qs = diag as usize;
        if qs >= qlen {
            return 0;
        }
        (qs, 0usize, (qlen - qs).min(tlen as usize))
    } else {
        let ts = (-diag) as usize;
        if ts >= tlen as usize {
            return 0;
        }
        (0usize, ts, qlen.min(tlen as usize - ts))
    };
    let mut cur = 0i32;
    let mut best = 0i32;
    let pp = prof.as_ptr();
    let tp = t.as_ptr();
    let mut off = qs * ALPH;
    for k in 0..len {
        let sym = unsafe { *tp.add(ts + k) as usize };
        cur += unsafe { *pp.add(off + sym) as i32 };
        off += ALPH;
        if cur < 0 {
            cur = 0;
        } else if cur > best {
            best = cur;
        }
    }
    best
}

fn cached_ext_matrices() -> &'static (ExtCache3, ExtMatrix2) {
    static CACHE: OnceLock<(ExtCache3, ExtMatrix2)> = OnceLock::new();
    CACHE.get_or_init(|| {
        let m = SubMatrix::mat3di(2.0);
        (ExtCache3::new(&m), ExtMatrix2::new(&m, EXT_MIN_SCORE))
    })
}

#[cfg(target_arch = "x86_64")]
fn has_popcnt() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| is_x86_feature_detected!("popcnt"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn filter_rank_select_popcnt(kms: &[u32], nonempty: &[u64], ranks: &[u32], out_ranks: &mut [u32; 32]) -> usize {
    let mut words = [0u64; 32];
    let mut ws = [0u32; 32];
    let mut bits = [0u8; 32];
    let mut nh = 0usize;
    for &km in kms {
        let km_u = km as usize;
        let w = km_u >> 6;
        let word = *nonempty.get_unchecked(w);
        let bit = (km_u & 63) as u8;
        if (word >> bit) & 1 != 0 {
            std::arch::x86_64::_mm_prefetch(ranks.as_ptr().add(w) as *const i8, std::arch::x86_64::_MM_HINT_T0);
            *words.get_unchecked_mut(nh) = word;
            *ws.get_unchecked_mut(nh) = w as u32;
            *bits.get_unchecked_mut(nh) = bit;
            nh += 1;
        }
    }
    for m in 0..nh {
        let w = *ws.get_unchecked(m) as usize;
        let word = *words.get_unchecked(m);
        let bit = *bits.get_unchecked(m);
        let below = word & ((1u64 << bit) - 1);
        *out_ranks.get_unchecked_mut(m) = *ranks.get_unchecked(w) + below.count_ones();
    }
    nh
}

enum KmerIndex {
    Compact {
        nonempty: Vec<u64>,
        ranks: Vec<u32>,
        offsets: Vec<u32>,
        entries: Vec<KmerEntry>,
    },
    Direct {
        offsets: Vec<u32>,
        entries: Vec<KmerEntry>,
    },
    Hashed {
        mask: usize,
        keys: Vec<u32>,
        ranges: Vec<(u32, u32)>,
        entries: Vec<KmerEntry>,
    },
}

impl KmerIndex {
    #[inline]
    fn get(&self, km: usize) -> &[KmerEntry] {
        match self {
            KmerIndex::Compact { nonempty, ranks, offsets, entries } => {
                let w = km >> 6;
                let b = km & 63;
                let word = unsafe { *nonempty.get_unchecked(w) };
                if (word >> b) & 1 == 0 {
                    return &[];
                }
                let r = unsafe { *ranks.get_unchecked(w) } as usize + (word & ((1u64 << b) - 1)).count_ones() as usize;
                let a = unsafe { *offsets.get_unchecked(r) } as usize;
                let e = unsafe { *offsets.get_unchecked(r + 1) } as usize;
                unsafe { entries.get_unchecked(a..e) }
            }
            KmerIndex::Direct { offsets, entries } => {
                let a = offsets[km] as usize;
                let b = offsets[km + 1] as usize;
                &entries[a..b]
            }
            KmerIndex::Hashed { mask, keys, ranges, entries } => {
                let k32 = km as u32;
                let mut slot = (k32.wrapping_mul(0x9e37_79b1) as usize) & *mask;
                loop {
                    let cur = unsafe { *keys.get_unchecked(slot) };
                    if cur == k32 {
                        let (a, b) = unsafe { *ranges.get_unchecked(slot) };
                        return &entries[a as usize..b as usize];
                    }
                    if cur == u32::MAX {
                        return &[];
                    }
                    slot = (slot + 1) & *mask;
                }
            }
        }
    }
}

#[inline]
fn pack_rec(seq: u32, pos: u16, km_lo: u32) -> u64 {
    ((seq as u64) << 34) | ((pos as u64) << 18) | (km_lo as u64)
}

fn check_direct_index_total(chunk_sums: &[usize]) -> Result<(Vec<usize>, usize), String> {
    let mut chunk_base = Vec::with_capacity(chunk_sums.len());
    let mut total = 0usize;
    for &s in chunk_sums {
        chunk_base.push(total);
        total = total
            .checked_add(s)
            .ok_or_else(|| "prefilter direct index entry count overflowed usize".to_string())?;
    }
    if total >= u32::MAX as usize {
        return Err(format!(
            "prefilter direct index has {total} entries, exceeding u32 offset limit ({})",
            u32::MAX - 1
        ));
    }
    Ok((chunk_base, total))
}

fn build_kmer_index_compact(t: &StructDb, pat: &[usize], span: usize, tsize: usize, threads: usize) -> KmerIndex {
    let nt = t.n();
    let threads = threads.max(1).min(nt.max(1));
    let bshift: u32 = 16;
    let bmask: u32 = (1u32 << bshift) - 1;
    let blen: usize = 1usize << bshift;
    let nb: usize = tsize.div_ceil(blen);
    debug_assert_eq!(tsize % 64, 0);
    debug_assert_eq!(blen % 64, 0);

    let per = nt.div_ceil(threads);
    let mut t_buckets: Vec<Vec<Vec<u64>>> = (0..threads)
        .map(|_| (0..nb).map(|_| Vec::new()).collect())
        .collect();

    std::thread::scope(|s| {
        for (tid, buckets) in t_buckets.iter_mut().enumerate() {
            let lo = (tid * per).min(nt);
            let hi = ((tid + 1) * per).min(nt);
            s.spawn(move || {
                let mut tmp: Vec<u64> = Vec::with_capacity(1024);
                let mut seen_km: Vec<u32> = Vec::new();
                let mut seen_gen: Vec<u16> = Vec::new();
                let mut gen_id = 0u16;
                for seq in lo..hi {
                    target_kmers_packed_dedup(
                        t.ss(seq),
                        t.ss_ascii(seq),
                        pat,
                        span,
                        &mut seen_km,
                        &mut seen_gen,
                        &mut gen_id,
                        &mut tmp,
                    );
                    let seq32 = seq as u32;
                    for &kv in &tmp {
                        let km = (kv >> 16) as u32;
                        let pos = kv as u16;
                        let b = (km >> bshift) as usize;
                        buckets[b].push(pack_rec(seq32, pos, km & bmask));
                    }
                }
            });
        }
    });

    let mut b_off = vec![0usize; nb + 1];
    let mut total = 0usize;
    for (b, bo) in b_off.iter_mut().enumerate().take(nb) {
        *bo = total;
        for tb in &t_buckets {
            total += tb[b].len();
        }
    }
    b_off[nb] = total;
    assert!(total < u32::MAX as usize, "prefilter index exceeds 2^32 entries");

    let n_words = tsize >> 6;
    let mut nonempty: Vec<u64> = vec![0u64; n_words];
    let mut ranks: Vec<u32> = vec![0u32; n_words];
    let mut entries: Vec<KmerEntry> = Vec::with_capacity(total);
    let b_offs: Vec<SyncCell<Vec<u32>>> = (0..nb).map(|_| SyncCell::new(Vec::new())).collect();

    // Partition spare capacity and initialized rank/occupancy arrays into provably disjoint
    // per-bucket slices so scoped workers initialize every slot before `entries.set_len(total)`.
    let written_entries = AtomicUsize::new(0);
    {
        let mut entries_rem: &mut [MaybeUninit<KmerEntry>] = &mut entries.spare_capacity_mut()[..total];
        let mut entry_buckets: Vec<SyncCell<&mut [MaybeUninit<KmerEntry>]>> = Vec::with_capacity(nb);
        let mut ne_rem: &mut [u64] = &mut nonempty[..];
        let mut ne_buckets: Vec<SyncCell<&mut [u64]>> = Vec::with_capacity(nb);
        let mut rk_rem: &mut [u32] = &mut ranks[..];
        let mut rk_buckets: Vec<SyncCell<&mut [u32]>> = Vec::with_capacity(nb);
        for b in 0..nb {
            let e_len = b_off[b + 1] - b_off[b];
            let (e_head, e_tail) = entries_rem.split_at_mut(e_len);
            entry_buckets.push(SyncCell::new(e_head));
            entries_rem = e_tail;

            let km_base = b * blen;
            let km_cnt = (tsize - km_base).min(blen);
            let n_bwords = km_cnt >> 6;
            let (ne_head, ne_tail) = ne_rem.split_at_mut(n_bwords);
            ne_buckets.push(SyncCell::new(ne_head));
            ne_rem = ne_tail;

            let (rk_head, rk_tail) = rk_rem.split_at_mut(n_bwords);
            rk_buckets.push(SyncCell::new(rk_head));
            rk_rem = rk_tail;
        }
        debug_assert!(entries_rem.is_empty());
        debug_assert!(ne_rem.is_empty());
        debug_assert!(rk_rem.is_empty());

        let tb_ref = &t_buckets;
        let bo_ref = &b_off;
        let b_offs_ref = &b_offs;
        let entry_buckets_ref = &entry_buckets;
        let ne_buckets_ref = &ne_buckets;
        let rk_buckets_ref = &rk_buckets;
        let written_ref = &written_entries;

        let next_b = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                let next_b = &next_b;
                s.spawn(move || {
                    let mut cnt = vec![0u32; blen];
                    loop {
                        let b = next_b.fetch_add(1, AOrd::Relaxed);
                        if b >= nb {
                            break;
                        }
                        let base_entry = bo_ref[b] as u32;
                        let end_entry = bo_ref[b + 1] as u32;
                        if base_entry == end_entry {
                            continue;
                        }
                        let km_base = b * blen;
                        let km_cnt = (tsize - km_base).min(blen);
                        cnt[..km_cnt].fill(0);
                        for tb in tb_ref {
                            for &r in &tb[b] {
                                cnt[(r & bmask as u64) as usize] += 1;
                            }
                        }
                        let n_bwords = km_cnt >> 6;
                        let mut local_sum = 0u32;
                        let mut local_ne = 0u32;
                        // SAFETY: each bucket index `b` is claimed at most once via `next_b.fetch_add(1)`.
                        let local_offs = unsafe { b_offs_ref[b].get_mut() };
                        let e_slice = unsafe { &mut **entry_buckets_ref[b].get_mut() };
                        let ne_slice = unsafe { &mut **ne_buckets_ref[b].get_mut() };
                        let rk_slice = unsafe { &mut **rk_buckets_ref[b].get_mut() };
                        local_offs.reserve(((end_entry - base_entry) as usize).min(km_cnt));
                        for w in 0..n_bwords {
                            let mut mask = 0u64;
                            let base_i = w << 6;
                            rk_slice[w] = local_ne;
                            for bit in 0..64 {
                                let c_ref = &mut cnt[base_i + bit];
                                let c = *c_ref;
                                *c_ref = local_sum;
                                if c != 0 {
                                    mask |= 1u64 << bit;
                                    local_offs.push(base_entry + local_sum);
                                    local_ne += 1;
                                    local_sum += c;
                                }
                            }
                            if mask != 0 {
                                ne_slice[w] = mask;
                            }
                        }
                        debug_assert_eq!(local_sum as usize, e_slice.len());
                        let mut filled = 0usize;
                        for tb in tb_ref {
                            for &r in &tb[b] {
                                let lo = (r & bmask as u64) as usize;
                                let slot = cnt[lo] as usize;
                                cnt[lo] = (slot + 1) as u32;
                                let seq = (r >> 34) as u32;
                                let pos = ((r >> 18) & 0xFFFF) as u16;
                                e_slice[slot].write(KmerEntry { seq, pos });
                                filled += 1;
                            }
                        }
                        debug_assert_eq!(filled, e_slice.len());
                        written_ref.fetch_add(filled, AOrd::Relaxed);
                    }
                });
            }
        });
    }
    assert_eq!(
        written_entries.load(AOrd::Relaxed),
        total,
        "compact kmer index failed to initialize all entry slots"
    );
    // SAFETY: all scoped workers joined and every element in `0..total` was written via `MaybeUninit::write`.
    unsafe { entries.set_len(total) };
    drop(t_buckets);

    let mut b_ne_off = vec![0usize; nb + 1];
    let mut total_ne = 0usize;
    for (b, slot) in b_ne_off.iter_mut().enumerate().take(nb) {
        *slot = total_ne;
        total_ne += unsafe { b_offs[b].get_ref().len() };
    }
    b_ne_off[nb] = total_ne;

    let mut offsets: Vec<u32> = Vec::with_capacity(total_ne + 1);
    let written_offs = AtomicUsize::new(0);
    {
        let (off_body, off_sentinel) = offsets.spare_capacity_mut()[..total_ne + 1].split_at_mut(total_ne);
        off_sentinel[0].write(total as u32);

        let mut off_rem: &mut [MaybeUninit<u32>] = off_body;
        let mut off_buckets: Vec<SyncCell<&mut [MaybeUninit<u32>]>> = Vec::with_capacity(nb);
        let mut rk_rem: &mut [u32] = &mut ranks[..];
        let mut rk_buckets: Vec<SyncCell<&mut [u32]>> = Vec::with_capacity(nb);
        for b in 0..nb {
            let o_len = b_ne_off[b + 1] - b_ne_off[b];
            let (o_head, o_tail) = off_rem.split_at_mut(o_len);
            off_buckets.push(SyncCell::new(o_head));
            off_rem = o_tail;

            let km_base = b * blen;
            let km_cnt = (tsize - km_base).min(blen);
            let n_bwords = km_cnt >> 6;
            let (rk_head, rk_tail) = rk_rem.split_at_mut(n_bwords);
            rk_buckets.push(SyncCell::new(rk_head));
            rk_rem = rk_tail;
        }
        debug_assert!(off_rem.is_empty());
        debug_assert!(rk_rem.is_empty());

        let b_offs_ref = &b_offs;
        let b_ne_ref = &b_ne_off;
        let off_buckets_ref = &off_buckets;
        let rk_buckets_ref = &rk_buckets;
        let written_offs_ref = &written_offs;

        let next_b = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                let next_b = &next_b;
                s.spawn(move || loop {
                    let b = next_b.fetch_add(1, AOrd::Relaxed);
                    if b >= nb {
                        break;
                    }
                    // SAFETY: each bucket index `b` is claimed at most once via `next_b.fetch_add(1)`.
                    let lo_offs = unsafe { b_offs_ref[b].get_ref() };
                    if lo_offs.is_empty() {
                        continue;
                    }
                    let dst = unsafe { &mut **off_buckets_ref[b].get_mut() };
                    debug_assert_eq!(dst.len(), lo_offs.len());
                    for (slot, &val) in dst.iter_mut().zip(lo_offs.iter()) {
                        slot.write(val);
                    }
                    written_offs_ref.fetch_add(lo_offs.len(), AOrd::Relaxed);
                    let add = b_ne_ref[b] as u32;
                    if add != 0 {
                        let r_slice = unsafe { &mut **rk_buckets_ref[b].get_mut() };
                        for r in r_slice.iter_mut() {
                            *r += add;
                        }
                    }
                });
            }
        });
    }
    assert_eq!(
        written_offs.load(AOrd::Relaxed),
        total_ne,
        "compact kmer index failed to initialize all offset slots"
    );
    // SAFETY: all scoped workers joined, every slot in `0..total_ne` and sentinel at `total_ne` were written.
    unsafe { offsets.set_len(total_ne + 1) };
    drop(b_offs);
    KmerIndex::Compact { nonempty, ranks, offsets, entries }
}

fn build_kmer_index_hashed(t: &StructDb, pat: &[usize], span: usize, threads: usize) -> KmerIndex {
    let nt = t.n();
    let per_thread: Vec<Mutex<Vec<(u32, u32, u16)>>> =
        (0..threads).map(|_| Mutex::new(Vec::with_capacity(4096))).collect();
    let tmp_bufs: Vec<Mutex<Vec<(u32, u16)>>> = (0..threads).map(|_| Mutex::new(Vec::new())).collect();
    par_for(nt, threads, 64, |th, i| {
        let mut b = tmp_bufs[th].lock().unwrap();
        target_kmers(t.ss(i), t.ss_ascii(i), pat, span, &mut b);
        let mut out = per_thread[th].lock().unwrap();
        for &(km, pos) in b.iter() {
            out.push((km, i as u32, pos));
        }
    });
    let total: usize = per_thread.iter().map(|m| m.lock().unwrap().len()).sum();
    let mut all: Vec<(u32, u32, u16)> = Vec::with_capacity(total);
    for m in per_thread {
        all.extend_from_slice(&m.into_inner().unwrap());
    }
    all.sort_unstable_by_key(|e| e.0);
    let mut entries = Vec::with_capacity(total);
    let mut unique = 0usize;
    let mut prev = u32::MAX;
    for &(km, seq, pos) in &all {
        if km != prev {
            unique += 1;
            prev = km;
        }
        entries.push(KmerEntry { seq, pos });
    }
    let cap = (unique.saturating_mul(2).max(16)).next_power_of_two();
    let mask = cap - 1;
    let mut keys = vec![u32::MAX; cap];
    let mut ranges = vec![(0u32, 0u32); cap];
    let mut i = 0usize;
    while i < all.len() {
        let km = all[i].0;
        let start = i as u32;
        while i < all.len() && all[i].0 == km {
            i += 1;
        }
        let mut slot = (km.wrapping_mul(0x9e37_79b1) as usize) & mask;
        while keys[slot] != u32::MAX {
            slot = (slot + 1) & mask;
        }
        keys[slot] = km;
        ranges[slot] = (start, i as u32);
    }
    KmerIndex::Hashed { mask, keys, ranges, entries }
}

fn build_kmer_index_direct(t: &StructDb, pat: &[usize], span: usize, tsize: usize, threads: usize) -> KmerIndex {
    let nt = t.n();
    let counts_raw: Vec<u32> = vec![0u32; tsize + 1];
    let counts: Vec<AtomicU32> = unsafe {
        let mut v = std::mem::ManuallyDrop::new(counts_raw);
        Vec::from_raw_parts(v.as_mut_ptr() as *mut AtomicU32, v.len(), v.capacity())
    };
    let bufs: Vec<Mutex<Vec<(u32, u16)>>> = (0..threads).map(|_| Mutex::new(Vec::new())).collect();
    par_for(nt, threads, 64, |th, i| {
        let mut b = bufs[th].lock().unwrap();
        target_kmers(t.ss(i), t.ss_ascii(i), pat, span, &mut b);
        for &(km, _) in b.iter() {
            counts[km as usize].fetch_add(1, AOrd::Relaxed);
        }
    });

    // Parallel 2-phase prefix sum over tsize + 1
    let n_chunks = (threads * 4).clamp(1, 256);
    let chunk_sz = (tsize + 1).div_ceil(n_chunks);
    let chunk_sums: Vec<usize> = par_map(n_chunks, threads, 1, |_, c| {
        let a = c * chunk_sz;
        let b = (a + chunk_sz).min(tsize + 1);
        let mut s = 0usize;
        for cnt in counts.iter().take(b).skip(a) {
            s += cnt.load(AOrd::Relaxed) as usize;
        }
        s
    });
    let (chunk_base, total) = check_direct_index_total(&chunk_sums).unwrap_or_else(|e| panic!("{e}"));
    par_for(n_chunks, threads, 1, |_, c| {
        let a = c * chunk_sz;
        let b = (a + chunk_sz).min(tsize + 1);
        let mut cur = chunk_base[c];
        for cnt in counts.iter().take(b).skip(a) {
            let v = cnt.load(AOrd::Relaxed) as usize;
            cnt.store(cur as u32, AOrd::Relaxed);
            cur += v;
        }
    });

    let mut entries = vec![KmerEntry::default(); total];
    let ep = SendPtr(entries.as_mut_ptr());
    par_for(nt, threads, 64, |th, i| {
        let ep = &ep;
        let mut b = bufs[th].lock().unwrap();
        target_kmers(t.ss(i), t.ss_ascii(i), pat, span, &mut b);
        for &(km, pos) in b.iter() {
            let slot = counts[km as usize].fetch_add(1, AOrd::Relaxed) as usize;
            unsafe { *ep.0.add(slot) = KmerEntry { seq: i as u32, pos } };
        }
    });
    let mut offsets: Vec<u32> = unsafe {
        let mut v = std::mem::ManuallyDrop::new(counts);
        Vec::from_raw_parts(v.as_mut_ptr() as *mut u32, v.len(), v.capacity())
    };
    offsets.rotate_right(1);
    offsets[0] = 0;
    KmerIndex::Direct { offsets, entries }
}

fn build_kmer_index(t: &StructDb, pat: &[usize], span: usize, tsize: usize, threads: usize) -> KmerIndex {
    let nt = t.n();
    let k = pat.len();
    let tot_res = t.total_residues();

    // Rank-Select compact MSD CSR for k == 6 (covers both 5k cluster DBs and 195k CATH50):
    // 8 MiB `nonempty` L3 occupancy filter + 4 MiB `ranks` + `4 * unique_kmers` B compact `offsets`
    // (cuts 256 MiB -> ~56 MiB on 195k CATH50, eliminates 2nd target_kmers pass & 60M atomics,
    // and rejects 80-99% of empty k-mer probes in L3 cache!).
    if k == 6 && nt < (1 << 30) && tot_res <= 64_000_000 {
        return build_kmer_index_compact(t, pat, span, tsize, threads);
    }

    // Use compact hashed CSR for small/medium DBs (k != 6)
    if nt <= 32_768 {
        return build_kmer_index_hashed(t, pat, span, threads);
    }

    // Direct CSR for large DBs (> 32k targets) with parallel 2-phase prefix sum
    build_kmer_index_direct(t, pat, span, tsize, threads)
}

pub fn kmer_prefilter_cpu(q: &StructDb, t: &StructDb, p: &PrefParams) -> Vec<Vec<PrefHit>> {
    let nq = q.n();
    let nt = t.n();
    if nq == 0 || nt == 0 {
        return vec![Vec::new(); nq];
    }
    let threads = effective_threads(p.threads);
    let k = if p.kmer_size == 0 {
        if t.total_residues() < 2_000_000_000 { 6 } else { 7 }
    } else {
        p.kmer_size.clamp(5, 7)
    };
    let (pat, span) = kmer_pattern(k, p.spaced_kmer);
    let tsize = pow20(k);

    let t0 = std::time::Instant::now();
    let kindex = build_kmer_index(t, &pat, span, tsize, threads);
    let t_idx = t0.elapsed();

    let kmer_mat = SubMatrix::mat3di(2.0);
    let diag_mat = SubMatrix::mat3di(2.0);
    let (three, two) = cached_ext_matrices();
    let t_ext = t0.elapsed();
    let max_kmer_list = if p.sensitivity >= 8.5 { 2048 } else { 1024 };

    #[derive(Clone, Copy)]
    #[repr(C)]
    struct ColdSlot {
        cand_gen: u32,
        scored_diag: i32,
        best_score: i32,
        best_diag: i32,
    }

    // Split hot/cold per-thread query state: 4-byte `hot` (`(gid16 << 16) | last_diag`) fits in
    // L3 across all 8 threads (~6 MiB total on 195k CATH50 vs 25 MiB AoS!), touching `cold` only
    // on actual double-hits (~1-2% of postings).
    struct QWs<'a> {
        gen: KmerGen<'a>,
        bias: Vec<f32>,
        prof: Vec<i8>,
        hot: Vec<u32>,
        cold: Vec<ColdSlot>,
        cand_ids: Vec<u32>,
        gid16: u16,
        gid_full: u32,
    }
    let wss: Vec<Mutex<Option<QWs>>> = (0..threads).map(|_| Mutex::new(None)).collect();
    #[cfg(target_arch = "x86_64")]
    let use_popcnt = has_popcnt();

    let res = par_map(nq, threads, 1, |th, qi| {
        let mut guard = wss[th].lock().unwrap();
        let ws = guard.get_or_insert_with(|| QWs {
            gen: KmerGen::new(k, three, two),
            bias: Vec::new(),
            prof: Vec::new(),
            hot: vec![0u32; nt],
            cold: vec![
                ColdSlot {
                    cand_gen: 0,
                    scored_diag: i32::MIN,
                    best_score: 0,
                    best_diag: 0,
                };
                nt
            ],
            cand_ids: Vec::with_capacity(1024),
            gid16: 0,
            gid_full: 0,
        });
        ws.gid16 = ws.gid16.wrapping_add(1);
        if ws.gid16 == 0 {
            ws.hot.fill(0);
            ws.gid16 = 1;
        }
        ws.gid_full = ws.gid_full.wrapping_add(1);
        if ws.gid_full == 0 {
            for c in &mut ws.cold {
                c.cand_gen = 0;
            }
            ws.gid_full = 1;
        }
        let gid16 = ws.gid16;
        let gid_hi = (gid16 as u32) << 16;
        let gid_full = ws.gid_full;
        ws.cand_ids.clear();

        let qss = q.ss(qi);
        let qraw = q.ss_ascii(qi);
        let qlen = qss.len();
        let ql = qlen as f32;
        if p.comp_bias_corr {
            diag_mat.local_bias_correction(qss, &mut ws.bias, p.comp_bias_corr_scale * 0.15);
        } else {
            ws.bias.clear();
            ws.bias.resize(qlen, 0.0);
        }
        ws.prof.resize(qlen * ALPH, 0);
        for (pos, &ss_pos) in qss.iter().enumerate() {
            let corr = ws.bias[pos].round().clamp(-32.0, 32.0) as i32;
            let row = &diag_mat.sub[ss_pos as usize];
            for (a, &rv) in row.iter().enumerate() {
                ws.prof[pos * ALPH + a] = (rv as i32 + corr).clamp(-128, 127) as i8;
            }
        }

        let QWs {
            ref mut gen,
            ref bias,
            ref prof,
            ref mut hot,
            ref mut cold,
            ref mut cand_ids,
            ..
        } = *ws;

        let mut process_entries = |entries: &[KmerEntry], i_u16: u16| {
            for e in entries {
                let tid = e.seq as usize;
                let diag_u16 = i_u16.wrapping_sub(e.pos);
                let hslot = unsafe { hot.get_unchecked_mut(tid) };
                let v = *hslot;
                if (v >> 16) as u16 != gid16 {
                    *hslot = gid_hi | (diag_u16 as u32);
                } else {
                    let last_d = v as u16;
                    if last_d == diag_u16 || (last_d.wrapping_sub(diag_u16) as i16).abs() <= 1 {
                        if (p.same_db && tid == qi) || !can_be_covered(p.cov, p.cov_mode, ql, t.len[tid] as f32) {
                            continue;
                        }
                        let d = diag_u16 as i16 as i32;
                        let cs = unsafe { cold.get_unchecked_mut(tid) };
                        if cs.cand_gen != gid_full {
                            cs.cand_gen = gid_full;
                            cs.best_score = 0;
                            cs.best_diag = d;
                            cs.scored_diag = i32::MIN;
                            cand_ids.push(tid as u32);
                        }
                        if p.diag_score {
                            if cs.scored_diag != d {
                                cs.scored_diag = d;
                                let sc = diag_ungapped_score(prof, qlen, t.ss(tid), d);
                                if sc > cs.best_score {
                                    cs.best_score = sc;
                                    cs.best_diag = d;
                                }
                            }
                        } else {
                            cs.best_score += 1;
                            cs.best_diag = d;
                        }
                    } else {
                        *hslot = gid_hi | (diag_u16 as u32);
                    }
                }
            }
        };

        let mut process_batch = |kms: &[u32], i_u16: u16| {
            if let KmerIndex::Compact { nonempty, ranks, offsets, entries } = &kindex {
                let mut hits_r = [0u32; 32];
                let nh;
                #[cfg(target_arch = "x86_64")]
                {
                    if use_popcnt {
                        nh = unsafe { filter_rank_select_popcnt(kms, nonempty, ranks, &mut hits_r) };
                    } else {
                        let mut c = 0usize;
                        for &km in kms {
                            let km_u = km as usize;
                            let w = km_u >> 6;
                            let word = unsafe { *nonempty.get_unchecked(w) };
                            let bit = km_u & 63;
                            if (word >> bit) & 1 != 0 {
                                hits_r[c] = unsafe { *ranks.get_unchecked(w) } + (word & ((1u64 << bit) - 1)).count_ones();
                                c += 1;
                            }
                        }
                        nh = c;
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let mut c = 0usize;
                    for &km in kms {
                        let km_u = km as usize;
                        let w = km_u >> 6;
                        let word = unsafe { *nonempty.get_unchecked(w) };
                        let bit = km_u & 63;
                        if (word >> bit) & 1 != 0 {
                            hits_r[c] = unsafe { *ranks.get_unchecked(w) } + (word & ((1u64 << bit) - 1)).count_ones();
                            c += 1;
                        }
                    }
                    nh = c;
                }
                if nh == 0 {
                    return;
                }
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    let p_lim = nh.min(8);
                    for m in 0..p_lim {
                        std::arch::x86_64::_mm_prefetch(
                            offsets.as_ptr().add(*hits_r.get_unchecked(m) as usize) as *const i8,
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
                let mut spans = [(0u32, 0u32); 32];
                #[allow(clippy::needless_range_loop)]
                for m in 0..nh {
                    #[cfg(target_arch = "x86_64")]
                    if m + 8 < nh {
                        unsafe {
                            std::arch::x86_64::_mm_prefetch(
                                offsets.as_ptr().add(*hits_r.get_unchecked(m + 8) as usize) as *const i8,
                                std::arch::x86_64::_MM_HINT_T0,
                            );
                        }
                    }
                    let r = unsafe { *hits_r.get_unchecked(m) } as usize;
                    let a = unsafe { *offsets.get_unchecked(r) };
                    let b = unsafe { *offsets.get_unchecked(r + 1) };
                    spans[m] = (a, b);
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(
                            entries.as_ptr().add(a as usize) as *const i8,
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
                for &(a, b) in &spans[..nh] {
                    process_entries(unsafe { entries.get_unchecked(a as usize..b as usize) }, i_u16);
                }
            } else {
                for &km in kms {
                    process_entries(kindex.get(km as usize), i_u16);
                }
            }
        };

        let mut kmer = [0u8; 8];
        let mut single_hit_fallback = false;
        let fast_k6 = !p.exact_kmer && k == 6;
        if qlen >= span {
            let mut kbatch = [0u32; 32];
            for i in 0..=qlen - span {
                let mut skip = false;
                let mut bc = 0.0f32;
                let mut self_sc = 0i32;
                for (d, &po) in pat.iter().enumerate() {
                    let c = qss[i + po];
                    if c >= SEED_ALPH as u8 || qraw[i + po].is_ascii_lowercase() {
                        skip = true;
                        break;
                    }
                    kmer[d] = c;
                    self_sc += kmer_mat.sub[c as usize][c as usize] as i32;
                    bc += bias[i + po];
                }
                if skip {
                    continue;
                }
                let base_thr = kmer_threshold_3di(p.sensitivity, k, self_sc);
                let thr = (base_thr - (bc * 1.5).round() as i32).max(4) as i16;
                let i_u16 = i as u16;
                if p.exact_kmer {
                    kbatch[0] = kmer_index(&kmer[..k]) as u32;
                    process_batch(&kbatch[..1], i_u16);
                } else if fast_k6 {
                    // Direct 3+3 expansion into 32-way batched Rank-Select lookup (zero Vec churn).
                    let k0 = kmer[0] as usize + 20 * (kmer[1] as usize + 20 * kmer[2] as usize);
                    let k1 = kmer[3] as usize + 20 * (kmer[4] as usize + 20 * kmer[5] as usize);
                    let s1_max = three.max_score3(k1);
                    let cutoff1 = thr.wrapping_sub(s1_max);
                    let r0 = three.row(k0);
                    let r1 = three.row(k1);
                    let (s0, i0) = (r0.score.as_slice(), r0.index.as_slice());
                    let (s1, i1) = (r1.score.as_slice(), r1.index.as_slice());
                    let mut gen_cnt = 0usize;
                    let mut nb = 0usize;
                    'k6: for p_i in 0..s0.len() {
                        let sp = s0[p_i];
                        if sp < cutoff1 {
                            break;
                        }
                        let cutoff2 = (thr as i32 - sp as i32) as i16;
                        let ki = i0[p_i] as u32;
                        for j in 0..s1.len() {
                            if gen_cnt >= max_kmer_list || s1[j] < cutoff2 {
                                break;
                            }
                            gen_cnt += 1;
                            kbatch[nb] = ki + (i1[j] as u32) * 8000;
                            nb += 1;
                            if nb == 32 {
                                process_batch(&kbatch[..32], i_u16);
                                nb = 0;
                            }
                        }
                        if gen_cnt >= max_kmer_list {
                            break 'k6;
                        }
                    }
                    if nb > 0 {
                        process_batch(&kbatch[..nb], i_u16);
                    }
                    if gen_cnt == 0 {
                        kbatch[0] = (k0 + k1 * 8000) as u32;
                        process_batch(&kbatch[..1], i_u16);
                    }
                } else {
                    gen.generate(&kmer[..k], thr, max_kmer_list);
                    if gen.out.is_empty() {
                        kbatch[0] = kmer_index(&kmer[..k]) as u32;
                        process_batch(&kbatch[..1], i_u16);
                    } else {
                        for chunk in gen.out.chunks(32) {
                            let n = chunk.len();
                            for (m, &km) in chunk.iter().enumerate() {
                                kbatch[m] = km as u32;
                            }
                            process_batch(&kbatch[..n], i_u16);
                        }
                    }
                }
            }
        } else {
            single_hit_fallback = true;
        }

        let mut hits = Vec::with_capacity(cand_ids.len() + 1);
        if p.same_db && qi < nt {
            hits.push(PrefHit { target: qi as u32, score: 65535, diag: 0 });
        }
        for &tid in cand_ids.iter() {
            let ti = tid as usize;
            let cs = cold[ti];
            if !p.diag_score || cs.best_score >= p.min_ungapped_score {
                hits.push(PrefHit {
                    target: tid,
                    score: cs.best_score,
                    diag: cs.best_diag,
                });
            }
        }
        // Very short query fallback (< span): score all coverage-feasible targets
        if single_hit_fallback {
            for ti in 0..nt {
                if p.same_db && ti == qi {
                    continue;
                }
                if !can_be_covered(p.cov, p.cov_mode, ql, t.len[ti] as f32) {
                    continue;
                }
                let sc = diag_ungapped_score(prof, qlen, t.ss(ti), 0);
                if sc >= p.min_ungapped_score {
                    hits.push(PrefHit { target: ti as u32, score: sc, diag: 0 });
                }
            }
        }
        finish_hits(hits, p.max_seqs)
    });
    if crate::util::prof_enabled() {
        eprintln!(
            "[PROF]   kmer_prefilter nq={} nt={} idx={:.3}s ext={:.3}s scan={:.3}s",
            nq,
            nt,
            t_idx.as_secs_f64(),
            (t_ext - t_idx).as_secs_f64(),
            (t0.elapsed() - t_ext).as_secs_f64()
        );
    }
    res
}

/// Exhaustive prefilter (Mode 2): all coverage-feasible target indices.
pub fn exhaustive_prefilter(q: &StructDb, t: &StructDb, p: &PrefParams) -> Vec<Vec<PrefHit>> {
    let nq = q.n();
    let nt = t.n();
    let threads = effective_threads(p.threads);
    par_map(nq, threads, 4, |_, qi| {
        let ql = q.len[qi] as f32;
        let mut hits = Vec::with_capacity(nt);
        for ti in 0..nt {
            if can_be_covered(p.cov, p.cov_mode, ql, t.len[ti] as f32) {
                let sc = if p.same_db && qi == ti { 65535 } else { 1 };
                hits.push(PrefHit { target: ti as u32, score: sc, diag: 0 });
            }
        }
        hits
    })
}

/// Dispatch prefilter according to `--prefilter-mode` and `--device`/`--gpu`.
pub fn run_prefilter(q: &StructDb, t: &StructDb, p: &PrefParams) -> Result<Vec<Vec<PrefHit>>, String> {
    match p.mode {
        2 => Ok(exhaustive_prefilter(q, t, p)),
        1 => match p.device.as_str() {
            "cpu" => Ok(ungapped_prefilter_cpu(q, t, p)),
            "gpu" => {
                if crate::gpu::gpu_available().is_none() {
                    return Err("--gpu / --device gpu requested but no usable CUDA GPU was found".into());
                }
                crate::gpu::gpu_ungapped_prefilter(q, t, p)
            }
            "auto" => {
                if crate::gpu::gpu_available().is_some() {
                    crate::gpu::gpu_ungapped_prefilter(q, t, p)
                } else {
                    Ok(ungapped_prefilter_cpu(q, t, p))
                }
            }
            d => Err(format!("unknown --device '{d}' (expected auto, cpu, or gpu)")),
        },
        0 => {
            // When user explicitly requests GPU (--gpu 1 / --device gpu), run the ultra-fast GPU ungapped 3Di prefilter!
            if p.device == "gpu" {
                if crate::gpu::gpu_available().is_none() {
                    return Err("--gpu / --device gpu requested but no usable CUDA GPU was found".into());
                }
                return crate::gpu::gpu_ungapped_prefilter(q, t, p);
            }
            // For small target DBs (<= 512), ungapped 3Di is faster than k-mer index build AND 100% recall
            // (and byte-exact between CPU and GPU in --device auto).
            if t.n() <= 512 && !p.exact_kmer {
                if p.device == "auto" && crate::gpu::gpu_available().is_some() {
                    crate::gpu::gpu_ungapped_prefilter(q, t, p)
                } else {
                    Ok(ungapped_prefilter_cpu(q, t, p))
                }
            } else {
                Ok(kmer_prefilter_cpu(q, t, p))
            }
        }
        m => Err(format!("unsupported --prefilter-mode {m} (expected 0, 1, or 2)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{build_aa2num, NUM2AA};
    use std::sync::{Arc, Barrier};

    fn make_synthetic_db(seqs: &[&[u8]]) -> StructDb {
        let aa2num = build_aa2num();
        let mut db = StructDb::empty();
        for (i, &raw) in seqs.iter().enumerate() {
            let off = db.ss_raw.len();
            db.keys.push(i as u32);
            db.names.push(format!("s{i}"));
            db.headers.push(format!("s{i}"));
            db.off.push(off);
            db.len.push(raw.len() as u32);
            db.file_idx.push(0);
            db.ss_raw.extend_from_slice(raw);
            db.aa_raw.extend_from_slice(raw);
            for &b in raw {
                let enc = aa2num[b as usize];
                db.ss_enc.push(enc);
                db.aa_enc.push(enc);
            }
        }
        db
    }

    fn kmer6_from_index(mut idx: u32) -> [u8; 6] {
        let mut out = [0u8; 6];
        for slot in &mut out {
            let c = (idx % 20) as usize;
            idx /= 20;
            *slot = NUM2AA[c];
        }
        out
    }

    fn unpack_entries(entries: &[KmerEntry]) -> Vec<(u32, u16)> {
        entries
            .iter()
            .map(|e| {
                let seq = e.seq;
                let pos = e.pos;
                (seq, pos)
            })
            .collect()
    }

    #[test]
    fn compact_index_matches_reference_postings_buckets_and_threads() {
        let (pat, span) = kmer_pattern(6, false);
        let tsize = pow20(6);
        assert_eq!(tsize, 64_000_000);

        // Construct sequences hitting:
        // - bucket 0 (km=0: AAAAAA)
        // - sparse middle buckets
        // - final partial bucket (km >= 976*65536 = 63_963_136 and max km = 63_999_999: YYYYYY)
        // - repeated seeds within the same sequence (must keep smallest pos only)
        // - masked lowercase and 'X' positions (must be excluded)
        // - empty / short sequences (< span)
        let mut s_final_a = Vec::new();
        s_final_a.extend_from_slice(&kmer6_from_index(63_963_136));
        s_final_a.extend_from_slice(b"X");
        s_final_a.extend_from_slice(&kmer6_from_index(63_999_999));
        s_final_a.extend_from_slice(b"a");
        s_final_a.extend_from_slice(&kmer6_from_index(63_963_136)); // repeated later

        let mut s_final_b = Vec::new();
        s_final_b.extend_from_slice(&kmer6_from_index(0));
        s_final_b.extend_from_slice(&kmer6_from_index(65_535)); // end of bucket 0
        s_final_b.extend_from_slice(&kmer6_from_index(65_536)); // start of bucket 1
        s_final_b.extend_from_slice(&kmer6_from_index(63_999_999));

        let mut s_masked = b"AAAAAAaAAAAAAXYYYYYYyyyyyy".to_vec();
        s_masked.extend_from_slice(&kmer6_from_index(12_345_678));

        let mut owned: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"ACD".to_vec(),
            b"xxxxxx".to_vec(),
            b"aaaaaa".to_vec(),
            s_final_a,
            s_final_b,
            s_masked,
        ];
        // Add deterministic pseudo-random sequences spanning many buckets
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..80 {
            let len = 10 + (i % 45);
            let mut seq = Vec::with_capacity(len);
            for j in 0..len {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let sym = if (rng & 31) == 0 {
                    b'X'
                } else if (rng & 31) == 1 {
                    NUM2AA[((rng >> 8) % 20) as usize].to_ascii_lowercase()
                } else {
                    NUM2AA[((rng >> 8) % 20) as usize]
                };
                if j == 0 && i % 7 == 0 {
                    seq.extend_from_slice(&kmer6_from_index(63_999_990 + (i as u32 % 10)));
                } else {
                    seq.push(sym);
                }
            }
            owned.push(seq);
        }
        let seq_refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        let db = make_synthetic_db(&seq_refs);

        let reference = build_kmer_index_hashed(&db, &pat, span, 1);

        // Collect every k-mer that appears in any sequence plus probe empty/boundary k-mers
        let mut probe_kmers: Vec<usize> = vec![
            0, 1, 63, 64, 65_535, 65_536, 131_071, 131_072, 12_345_678,
            63_963_135, 63_963_136, 63_963_137, 63_999_998, 63_999_999,
        ];
        let mut tmp = Vec::new();
        for i in 0..db.n() {
            target_kmers(db.ss(i), db.ss_ascii(i), &pat, span, &mut tmp);
            for &(km, _) in &tmp {
                probe_kmers.push(km as usize);
            }
        }
        probe_kmers.sort_unstable();
        probe_kmers.dedup();

        // Compare compact index across 1t, 4t, 8t against reference postings & exact ordering
        for threads in [1usize, 4, 8] {
            let compact = build_kmer_index_compact(&db, &pat, span, tsize, threads);
            for &km in &probe_kmers {
                let mut ref_p = unpack_entries(reference.get(km));
                let cmp_p = unpack_entries(compact.get(km));
                // Compact index preserves ascending seq order across worker shards
                ref_p.sort_unstable();
                assert_eq!(
                    cmp_p, ref_p,
                    "posting mismatch for km={km} threads={threads}"
                );
                // Verify compact postings are strictly sorted by seq (ascending)
                for win in cmp_p.windows(2) {
                    assert!(win[0].0 < win[1].0, "duplicate or unsorted seq for km={km}: {win:?}");
                }
            }
        }

        // Also verify empty DB (total == 0) builds safely without uninitialized reads
        let empty_db = make_synthetic_db(&[b"AAA", b"xxxxx", b"aaaaaa"]);
        let empty_idx = build_kmer_index_compact(&empty_db, &pat, span, tsize, 4);
        assert!(empty_idx.get(0).is_empty());
        assert!(empty_idx.get(63_999_999).is_empty());

        // Compare full kmer_prefilter_cpu results across 1t, 4t, 8t for BOTH exact_kmer and fast_k6
        for exact_kmer in [true, false] {
            let base_params = PrefParams {
                mode: 0,
                sensitivity: 7.5,
                kmer_size: 6,
                spaced_kmer: false,
                exact_kmer,
                diag_score: true,
                comp_bias_corr: true,
                comp_bias_corr_scale: 1.0,
                min_ungapped_score: 8,
                max_seqs: 100,
                cov: 0.0,
                cov_mode: 0,
                threads: 1,
                device: "cpu".to_string(),
                same_db: false,
            };
            let hits_1t = kmer_prefilter_cpu(&db, &db, &base_params);
            assert!(
                hits_1t.iter().any(|h| !h.is_empty()),
                "kmer_prefilter_cpu produced zero hits (exact_kmer={exact_kmer})"
            );
            for threads in [4usize, 8] {
                let mut p = base_params.clone();
                p.threads = threads;
                let hits_mt = kmer_prefilter_cpu(&db, &db, &p);
                assert_eq!(
                    hits_mt, hits_1t,
                    "prefilter hits differed at threads={threads} exact_kmer={exact_kmer}"
                );
            }
        }
    }

    #[test]
    fn kmer_prefilter_scores_diag_minus_one_without_sentinel_collision() {
        // Target is query shifted right by 1 residue -> double-hits fall strictly on diag = -1.
        let q_seq = b"ACDEFGHIKLMNPQRSTVWY";
        let t_seq = b"QACDEFGHIKLMNPQRSTVWY";
        let qdb = make_synthetic_db(&[q_seq]);
        let tdb = make_synthetic_db(&[t_seq]);
        let p = PrefParams {
            mode: 0,
            sensitivity: 7.5,
            kmer_size: 6,
            spaced_kmer: false,
            exact_kmer: false,
            diag_score: true,
            comp_bias_corr: false,
            comp_bias_corr_scale: 1.0,
            min_ungapped_score: 20,
            max_seqs: 10,
            cov: 0.0,
            cov_mode: 0,
            threads: 1,
            device: "cpu".to_string(),
            same_db: false,
        };
        let hits = kmer_prefilter_cpu(&qdb, &tdb, &p);
        assert_eq!(hits[0].len(), 1, "double-hit on diag=-1 must be scored and emitted");
        assert_eq!(hits[0][0].diag, -1);
        assert!(hits[0][0].score >= 20);
    }

    #[test]
    fn target_kmers_packed_dedup_matches_reference_across_gen_wrap() {
        let aa2num = build_aa2num();
        let raw = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYxacdefYYYYYYAAAAAA";
        let enc: Vec<u8> = raw.iter().map(|&b| aa2num[b as usize]).collect();
        let mut seen_km = Vec::new();
        let mut seen_gen = Vec::new();
        let mut gen_id = u16::MAX - 2;
        let mut out_packed = Vec::new();
        let mut out_ref = Vec::new();

        for (spaced, k) in [(false, 6usize), (true, 6), (false, 5)] {
            let (pat, span) = kmer_pattern(k, spaced);
            target_kmers(&enc, raw, &pat, span, &mut out_ref);
            // Step across u16::MAX -> 0 (wrap reset) -> 1 -> 2
            for _ in 0..6 {
                target_kmers_packed_dedup(
                    &enc,
                    raw,
                    &pat,
                    span,
                    &mut seen_km,
                    &mut seen_gen,
                    &mut gen_id,
                    &mut out_packed,
                );
                let mut unpacked: Vec<(u32, u16)> = out_packed
                    .iter()
                    .map(|&kv| ((kv >> 16) as u32, kv as u16))
                    .collect();
                unpacked.sort_unstable();
                assert_eq!(unpacked, out_ref, "gen_id wrap mismatch (k={k}, spaced={spaced}, gen_id={gen_id})");
            }
        }
    }

    #[test]
    fn direct_index_total_u32_overflow_guard() {
        let max_ok = (u32::MAX - 1) as usize;
        let (bases, tot) = check_direct_index_total(&[100, max_ok - 100]).expect("just below u32::MAX must pass");
        assert_eq!(bases, vec![0, 100]);
        assert_eq!(tot, max_ok);

        assert!(check_direct_index_total(&[u32::MAX as usize]).is_err());
        assert!(check_direct_index_total(&[u32::MAX as usize - 10, 11]).is_err());
        assert!(check_direct_index_total(&[usize::MAX - 5, 10]).is_err());
    }

    #[test]
    fn ext_cache3_concurrent_cold_init_and_warm_reuse() {
        let mat = SubMatrix::mat3di(2.0);
        let cache = Arc::new(ExtCache3::new(&mat));
        let keys: Vec<usize> = vec![0, 1, 19, 400, 1234, 7999];
        let n_threads = 8usize;
        let barrier = Arc::new(Barrier::new(n_threads));

        // Capture pointer addresses and cloned contents from simultaneous cold first access
        type RowSnap = (usize, Vec<i16>, Vec<u16>);
        let results: Vec<Vec<RowSnap>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let c = Arc::clone(&cache);
                let b = Arc::clone(&barrier);
                let ks = &keys;
                handles.push(s.spawn(move || {
                    b.wait();
                    ks.iter()
                        .map(|&k| {
                            let row = c.row(k);
                            (row as *const ExtRow as usize, row.score.clone(), row.index.clone())
                        })
                        .collect::<Vec<_>>()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let ref_sub = SortedSub::new(&mat);
        for (idx, &k) in keys.iter().enumerate() {
            let expected = ref_sub.build_row3(k, EXT_MIN_SCORE);
            let warm = cache.row(k);
            let warm_ptr = warm as *const ExtRow as usize;
            assert_eq!(warm.score, expected.score, "score ordering mismatch for 3-mer {k}");
            assert_eq!(warm.index, expected.index, "index ordering mismatch for 3-mer {k}");
            for row_snaps in &results {
                assert_eq!(row_snaps[idx].0, warm_ptr, "all threads must share single OnceLock ExtRow");
                assert_eq!(row_snaps[idx].1, expected.score);
                assert_eq!(row_snaps[idx].2, expected.index);
            }
        }
    }
}
