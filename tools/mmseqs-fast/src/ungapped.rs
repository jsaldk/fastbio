//! Exhaustive ungapped prefilter, port of MMseqs2 `ungappedprefilter` (CPU path,
//! `SmithWaterman::ungapped_alignment`) with an optional CUDA backend.
//!
//! Upstream scores every (query, target) pair with a striped 8-bit kernel:
//! `S = subs_u8(adds_u8(S_diag, p), bias)` with `p = sub[t][q] + compbias[q] + bias`,
//! i.e. per diagonal `S = clamp(S + s, 0, 255 - bias)`, and returns the maximum cell.
//! Every implementation here reproduces that value exactly:
//! - CPU: the same saturating u8 recurrence (AVX-512BW / AVX2 in `csrc/ungapped_*.c`, scalar here).
//! - GPU: uncapped per-diagonal maximum `M`, reported as `min(M, 255 - bias)`. This is
//!   identical: until a cell first exceeds the cap both recurrences agree, and once one does
//!   the capped maximum is the cap itself.
//!
//! Hits are kept if `score > min_ungapped_score` or the pair is an identity (same key and
//! same database), sorted by score desc / target key asc, and cut at `max_seqs`
//! (diagonal is always 0, as upstream writes it).

use crate::matrix::{SubMatrix, ALPH, X};
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use std::borrow::Cow;
use std::cmp::Ordering;

/// Per-query profile in upstream layout: `lin[r * len + i] = sub[r][q[i]] + cb[i] + bias`.
pub struct UngappedProfile {
    pub len: usize,
    pub bias: u8,
    /// Upper clamp of the u8 recurrence: `255 - bias`.
    pub cap: u8,
    pub lin: Vec<u8>,
}

impl UngappedProfile {
    /// Mirrors `SmithWaterman::ssw_init` for a sequence query with `tinySubMat`.
    pub fn new(q: &[u8], m: &SubMatrix, comp_bias_corr: bool, comp_bias_scale: f32) -> UngappedProfile {
        let len = q.len();
        let mut cb = vec![0i8; len];
        let mut comp_min: i32 = 0;
        if comp_bias_corr {
            let mut tmp = Vec::new();
            m.local_bias_correction(q, &mut tmp, comp_bias_scale);
            for i in 0..len {
                // (int8_t)(float) truncates the rounded-away-from-zero value
                let v = if tmp[i] < 0.0 { tmp[i] - 0.5 } else { tmp[i] + 0.5 };
                cb[i] = v as i8;
                comp_min = comp_min.min(cb[i] as i32);
            }
        }
        let mut mat_min: i32 = 0;
        for a in 0..ALPH {
            for b in 0..ALPH {
                mat_min = mat_min.min(m.sub[a][b] as i8 as i32);
            }
        }
        let bias = mat_min.abs() + comp_min.abs();
        assert!(bias <= 255, "ungapped profile bias {bias} does not fit in u8");
        let mut lin = vec![0u8; ALPH * len];
        for r in 0..ALPH {
            let row = &m.sub[r];
            for i in 0..len {
                let v = row[q[i] as usize] as i8 as i32 + cb[i] as i32 + bias;
                assert!((0..=255).contains(&v), "ungapped profile value {v} out of u8 range");
                lin[r * len + i] = v as u8;
            }
        }
        UngappedProfile { len, bias: bias as u8, cap: 255 - bias as u8, lin }
    }

    /// Signed score `sub[r][q[i]] + cb[i]` (profile value without the bias).
    #[inline]
    pub fn score(&self, r: usize, i: usize) -> i32 {
        self.lin[r * self.len + i] as i32 - self.bias as i32
    }
}

/// Scalar reference of upstream's saturating u8 kernel.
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

/// Uncapped per-diagonal maximum clamped to the cap (the GPU formulation), for tests.
pub fn ungapped_score_uncapped(p: &UngappedProfile, t: &[u8]) -> i32 {
    let l = p.len as i64;
    let n = t.len() as i64;
    let mut best = 0i64;
    for d in -(n - 1)..l {
        let mut s = 0i64;
        let (mut i, mut j) = if d >= 0 { (d, 0) } else { (0, -d) };
        while i < l && j < n {
            s = (s + p.score(t[j as usize] as usize, i as usize) as i64).max(0);
            best = best.max(s);
            i += 1;
            j += 1;
        }
    }
    best.min(p.cap as i64) as i32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Avx512,
    Avx2,
    Scalar,
}

pub fn detect_isa() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            return Isa::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return Isa::Avx2;
        }
    }
    Isa::Scalar
}

extern "C" {
    fn mmsf_ungapped_profile_avx2(lin: *const u8, len: i32, bias: u8, out: *mut u8);
    fn mmsf_ungapped_score_avx2(prof: *const u8, len: i32, bias: u8, t: *const u8, tlen: i32, work: *mut u8) -> i32;
    fn mmsf_ungapped_pair_w2_avx512(raw: *const u8, bias: u8, x: *const u8, nx: usize, y: *const u8, ny: usize) -> u32;
    fn mmsf_ungapped_profile_avx512(lin: *const u8, len: i32, bias: u8, out: *mut u8);
    fn mmsf_ungapped_score_avx512(prof: *const u8, len: i32, bias: u8, t: *const u8, tlen: i32, work: *mut u8) -> i32;
}

/// A query profile prepared for one ISA, plus scratch space.
pub struct Scorer<'a> {
    isa: Isa,
    p: &'a UngappedProfile,
    striped: Vec<u8>,
    work: Vec<u8>,
}

impl<'a> Scorer<'a> {
    pub fn new(p: &'a UngappedProfile, isa: Isa) -> Scorer<'a> {
        let lanes = match isa {
            Isa::Avx512 => 64,
            Isa::Avx2 => 32,
            Isa::Scalar => 0,
        };
        let mut striped = Vec::new();
        let mut work = Vec::new();
        if lanes > 0 {
            let w = p.len.div_ceil(lanes).max(1);
            // +64 so the C side can align to 64 bytes inside the buffer
            striped = vec![0u8; ALPH * w * lanes + 64];
            work = vec![0u8; 2 * w * lanes + 64];
            let len = p.len as i32;
            // SAFETY: buffers sized for ALPH*W*lanes (+ alignment slack) as the C side expects.
            unsafe {
                match isa {
                    Isa::Avx512 => mmsf_ungapped_profile_avx512(p.lin.as_ptr(), len, p.bias, striped.as_mut_ptr()),
                    Isa::Avx2 => mmsf_ungapped_profile_avx2(p.lin.as_ptr(), len, p.bias, striped.as_mut_ptr()),
                    Isa::Scalar => unreachable!(),
                }
            }
        }
        Scorer { isa, p, striped, work }
    }

    #[inline]
    fn score_pair_w2(&self, x: &[u8], y: &[u8]) -> (i32, i32) {
        assert!(self.isa == Isa::Avx512 && (65..=128).contains(&self.p.len));
        // SAFETY: this scorer has the two-vector striped profile. Both targets
        // use the same validated residue codes and length bounds as score().
        let pair = unsafe {
            mmsf_ungapped_pair_w2_avx512(
                self.striped.as_ptr(), self.p.bias, x.as_ptr(), x.len(), y.as_ptr(), y.len(),
            )
        };
        ((pair & 255) as i32, (pair >> 8) as i32)
    }

    #[inline]
    pub fn score(&mut self, t: &[u8]) -> i32 {
        if self.p.len == 0 || t.is_empty() {
            return 0;
        }
        let len = self.p.len as i32;
        let tl = t.len() as i32;
        // SAFETY: profile/work buffers were built for this query length and ISA.
        unsafe {
            match self.isa {
                Isa::Avx512 => mmsf_ungapped_score_avx512(self.striped.as_ptr(), len, self.p.bias, t.as_ptr(), tl, self.work.as_mut_ptr()),
                Isa::Avx2 => mmsf_ungapped_score_avx2(self.striped.as_ptr(), len, self.p.bias, t.as_ptr(), tl, self.work.as_mut_ptr()),
                Isa::Scalar => ungapped_score_scalar(self.p, t, &mut self.work),
            }
        }
    }
}

/// Target residue codes as upstream scores them: raw characters in 32..=52 or >= 97
/// (lower case, digits, '*', '-') become X (`runFilterOnCpu` target masking).
pub fn target_codes(t: &SeqDb) -> Cow<'_, [u8]> {
    let masked = |c: u8| (32..=52).contains(&c) || c >= 97;
    if !t.raw.iter().any(|&c| masked(c)) {
        return Cow::Borrowed(&t.enc);
    }
    Cow::Owned(t.raw.iter().zip(t.enc.iter()).map(|(&c, &e)| if masked(c) { X } else { e }).collect())
}

/// `Util::canBeCovered` (f32 arithmetic as upstream).
#[inline]
pub fn can_be_covered(cov_thr: f32, cov_mode: u8, ql: f32, tl: f32) -> bool {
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

/// `hit_t::compareHitsByScoreAndId`: |score| desc, then target key asc (a total order).
#[inline]
pub fn cmp_hits(a: &PrefHit, b: &PrefHit) -> Ordering {
    b.score.abs().cmp(&a.score.abs()).then(a.target.cmp(&b.target))
}

/// Keep the `k` best hits (unsorted) in `v`.
pub fn keep_top(v: &mut Vec<PrefHit>, k: usize) {
    if v.len() > k {
        if k == 0 {
            v.clear();
            return;
        }
        v.select_nth_unstable_by(k - 1, cmp_hits);
        v.truncate(k);
    }
}

/// The matrix upstream `ungappedprefilter` uses for proteins: BLOSUM62 at bitFactor 2, bias 0.
pub fn prefilter_matrix() -> SubMatrix {
    SubMatrix::blosum62(2.0, 0.0)
}

/// Exhaustive ungapped prefilter. Routes to the GPU when `p.device` is "gpu" (required)
/// or "auto" (if a usable GPU is found), otherwise runs on the CPU.
pub fn ungapped_prefilter(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool) -> Vec<Vec<PrefHit>> {
    match p.device.as_str() {
        "cpu" => ungapped_prefilter_cpu(q, t, p, same_db),
        "gpu" => {
            if crate::gpu::gpu_available().is_none() {
                panic!("--device gpu requested but no usable CUDA GPU was found");
            }
            crate::gpu::gpu_ungapped_prefilter(q, t, p, same_db).unwrap_or_else(|e| panic!("GPU ungapped prefilter failed: {e}"))
        }
        "auto" => {
            if crate::gpu::gpu_available().is_some() {
                crate::gpu::gpu_ungapped_prefilter(q, t, p, same_db).unwrap_or_else(|e| panic!("GPU ungapped prefilter failed: {e}"))
            } else {
                ungapped_prefilter_cpu(q, t, p, same_db)
            }
        }
        d => panic!("unknown device '{d}' (expected auto, gpu or cpu)"),
    }
}

/// Upstream hit filter for one scored pair.
#[inline]
pub fn accept_hit(score: i32, qkey: usize, tkey: usize, same_db: bool, min_score: i32) -> bool {
    (same_db && qkey == tkey) || score > min_score
}

/// Final per-query ordering and `max_seqs` cut.
pub fn finish_hits(mut v: Vec<PrefHit>, max_seqs: usize) -> Vec<PrefHit> {
    keep_top(&mut v, max_seqs);
    v.sort_unstable_by(cmp_hits);
    v
}

pub fn ungapped_prefilter_cpu(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool) -> Vec<Vec<PrefHit>> {
    ungapped_prefilter_cpu_isa(q, t, p, same_db, detect_isa())
}

pub fn ungapped_prefilter_cpu_isa(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool, isa: Isa) -> Vec<Vec<PrefHit>> {
    let m = prefilter_matrix();
    let tcodes = target_codes(t);
    let nq = q.n();
    let nt = t.n();
    let threads = crate::util::effective_threads(p.threads);
    // split targets into blocks only when there are too few queries to feed all threads
    let want = threads * 4;
    let nblocks = if nq >= want || nt == 0 { 1 } else { want.div_ceil(nq.max(1)).min(nt.div_ceil(256)).max(1) };
    let bsize = nt.div_ceil(nblocks).max(1);
    let tasks = nq * nblocks;
    let part: Vec<Vec<PrefHit>> = crate::util::par_map(tasks, threads, 1, |_, task| {
        let qi = task / nblocks;
        let b = task % nblocks;
        let qs = q.seq(qi);
        let prof = UngappedProfile::new(qs, &m, p.comp_bias_corr, p.comp_bias_corr_scale);
        let mut sc = Scorer::new(&prof, isa);
        let ql = qs.len() as f32;
        let mut hits = Vec::new();
        let tend = ((b + 1) * bsize).min(nt);
        let codes = |ti: usize| {
            let o = t.off[ti];
            &tcodes[o..o + t.len[ti] as usize]
        };
        let mut collect = |ti: usize, score: i32| {
            if accept_hit(score, qi, ti, same_db, p.min_ungapped_score) {
                hits.push(PrefHit { target: ti as u32, score, diag: 0 });
                if hits.len() >= 4 * p.max_seqs.max(64) {
                    keep_top(&mut hits, p.max_seqs);
                }
            }
        };
        let eligible = |ti: usize| can_be_covered(p.cov, p.cov_mode, ql, t.len[ti] as f32);
        let mut targets = (b * bsize..tend).filter(|&ti| eligible(ti));
        if isa == Isa::Avx512 && (65..=128).contains(&qs.len()) {
            while let Some(i) = targets.next() {
                if let Some(j) = targets.next() {
                    let (x, y) = sc.score_pair_w2(codes(i), codes(j));
                    collect(i, x);
                    collect(j, y);
                } else {
                    collect(i, sc.score(codes(i)));
                }
            }
        } else {
            for i in targets {
                collect(i, sc.score(codes(i)));
            }
        }
        keep_top(&mut hits, p.max_seqs);
        hits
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

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn seq(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| (self.next() % 21) as u8).collect()
        }
    }

    fn isas() -> Vec<Isa> {
        let mut v = vec![Isa::Scalar];
        if is_x86_feature_detected!("avx2") {
            v.push(Isa::Avx2);
        }
        if is_x86_feature_detected!("avx512bw") {
            v.push(Isa::Avx512);
        }
        v
    }

    #[test]
    fn kernels_agree_random_and_saturating() {
        let m = prefilter_matrix();
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let mut cases: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for &ql in &[1usize, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 511, 513, 700, 1100] {
            for &tl in &[1usize, 5, 40, 300, 1000] {
                cases.push((rng.seq(ql), rng.seq(tl)));
            }
        }
        // shared segments push the score to the u8 cap
        for &(ql, tl) in &[(80usize, 120usize), (300, 300), (600, 50), (40, 900)] {
            let a = rng.seq(ql);
            let mut b = rng.seq(tl);
            let k = ql.min(tl) / 2;
            b[tl - k..].copy_from_slice(&a[..k]);
            cases.push((a.clone(), b));
            cases.push((a.clone(), a));
        }
        for (qs, ts) in &cases {
            for &cb in &[true, false] {
                let prof = UngappedProfile::new(qs, &m, cb, 1.0);
                let want = ungapped_score_uncapped(&prof, ts);
                for isa in isas() {
                    let mut sc = Scorer::new(&prof, isa);
                    assert_eq!(sc.score(ts), want, "isa {isa:?} ql {} tl {} cb {cb}", qs.len(), ts.len());
                }
            }
        }
    }

    #[test]
    fn identical_sequence_hits_cap() {
        let m = prefilter_matrix();
        let mut rng = Rng(7);
        let a = rng.seq(400);
        let prof = UngappedProfile::new(&a, &m, true, 1.0);
        let mut sc = Scorer::new(&prof, detect_isa());
        assert_eq!(sc.score(&a), prof.cap as i32);
    }

    #[test]
    fn paired_w2_matches_single_target_in_both_orders() {
        if detect_isa() != Isa::Avx512 {
            return;
        }
        let m = prefilter_matrix();
        let mut rng = Rng(12345);
        for len in [65, 66, 96, 127, 128] {
            let q = rng.seq(len);
            for bias in [false, true] {
                let p = UngappedProfile::new(&q, &m, bias, 1.0);
                let mut sc = Scorer::new(&p, Isa::Avx512);
                for n in [0, 1, 64, 96, 128, 450] {
                    let x = rng.seq(n);
                    let a = sc.score(&q);
                    let b = sc.score(&x);
                    assert_eq!(sc.score_pair_w2(&q, &x), (a, b));
                    assert_eq!(sc.score_pair_w2(&x, &q), (b, a));
                }
            }
        }
    }

    #[test]
    fn split_and_unsplit_queries_match_on_ties() {
        let m = prefilter_matrix();
        let queries = b">q\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG\n".repeat(4);
        let targets = b">t\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG\n".repeat(513);
        let q = SeqDb::parse_fasta(&queries, &m).unwrap();
        let t = SeqDb::parse_fasta(&targets, &m).unwrap();
        for max_seqs in [0, 1, 17, 513] {
            let mut p = Params { threads: 1, max_seqs, ..Params::default() };
            let reference = ungapped_prefilter_cpu_isa(&q, &t, &p, false, Isa::Scalar);
            p.threads = 4;
            let actual = ungapped_prefilter_cpu_isa(&q, &t, &p, false, Isa::Scalar);
            assert_eq!(actual, reference);
            for row in actual {
                assert_eq!(row.len(), max_seqs);
                assert!(row.iter().enumerate().all(|(i, hit)| hit.target as usize == i));
            }
        }
    }

    #[test]
    fn prefilter_order_cut_and_identity() {
        let m = prefilter_matrix();
        let fasta = b">q1\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV\n>q2\nWWWWCCCC\n>t1\nMKTAYIAKQRQISFVKSHFSRQ\n>t2\nmktayiakqrqisfvkshfsrq\n>t3\nGLIEVQAPILSRVGDGTQDNLSG\n";
        let db = SeqDb::parse_fasta(fasta, &m).unwrap();
        let mut p = Params { threads: 2, device: "cpu".into(), ..Params::default() };
        let r = ungapped_prefilter(&db, &db, &p, true);
        assert_eq!(r.len(), 5);
        // lower-case target is masked to X: only the identity pair survives for t2
        assert!(r[3].iter().any(|h| h.target == 3));
        assert!(!r[0].iter().any(|h| h.target == 3));
        // the short query keeps its identity hit even if below threshold
        assert!(r[1].iter().any(|h| h.target == 1));
        for v in &r {
            for w in v.windows(2) {
                assert_ne!(cmp_hits(&w[0], &w[1]), Ordering::Greater);
            }
        }
        p.max_seqs = 1;
        let r1 = ungapped_prefilter(&db, &db, &p, true);
        assert_eq!(r1[0], vec![r[0][0]]);
        let rs = ungapped_prefilter_cpu_isa(&db, &db, &Params { max_seqs: 1, threads: 1, ..p.clone() }, true, Isa::Scalar);
        assert_eq!(rs, r1);
    }
}
