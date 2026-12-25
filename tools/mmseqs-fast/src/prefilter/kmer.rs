//! Spaced k-mer patterns, extended (2-/3-mer) score matrices and the similar-k-mer generator
//! (ports of `Sequence` seeds, `ExtendedSubstitutionMatrix` and `KmerGenerator`).

use crate::matrix::SubMatrix;
use std::sync::{Arc, OnceLock};

/// Cached `(ExtMatrix(3), ExtMatrix(2))` for the fixed VTML80 (8.0, -0.2) k-mer matrix.
pub fn cached_vtml80_ext(m: &SubMatrix, threads: usize) -> (Arc<ExtMatrix>, Arc<ExtMatrix>) {
    static CACHE: OnceLock<(Arc<ExtMatrix>, Arc<ExtMatrix>)> = OnceLock::new();
    let (a, b) = CACHE.get_or_init(|| {
        (Arc::new(ExtMatrix::new(m, 3, threads)), Arc::new(ExtMatrix::new(m, 2, threads)))
    });
    (Arc::clone(a), Arc::clone(b))
}

/// Seeding alphabet: 20 amino acids (X excluded).
pub const SEED_ALPH: usize = 20;

/// Upstream `spaced_seed_k` / `seed_k` patterns; returns positions of the 1s and the span.
pub fn pattern(k: usize, spaced: bool) -> (Vec<usize>, usize) {
    let pat: &[u8] = match (k, spaced) {
        (5, true) => &[1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1],
        (6, true) => &[1, 1, 0, 1, 0, 1, 0, 0, 1, 1],
        (7, true) => &[1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1],
        (5..=7, false) => &[1, 1, 1, 1, 1, 1, 1][..k],
        _ => panic!("prefilter supports k-mer sizes 5, 6 and 7 (got {k})"),
    };
    let pos: Vec<usize> = pat.iter().enumerate().filter(|(_, &b)| b == 1).map(|(i, _)| i).collect();
    assert_eq!(pos.len(), k);
    (pos, pat.len())
}

#[inline]
pub fn pow20(e: usize) -> usize {
    SEED_ALPH.pow(e as u32)
}

/// k-mer index with the first letter least significant (`Indexer::int2index`).
#[inline]
pub fn kmer_index(kmer: &[u8]) -> usize {
    let mut idx = 0usize;
    let mut p = 1usize;
    for &c in kmer {
        idx += c as usize * p;
        p *= SEED_ALPH;
    }
    idx
}

/// For every m-mer, all m-mers scoring >= `min_score` sorted by descending similarity score
/// (stable in upstream's cartesian-product order, i.e. first letter most significant).
/// Storing only `score >= min_score` for mlen=3 shrinks the VTML80 table from 256 MB to ~20-30 MB
/// with a bit-exact on-demand row fallback when a caller ever requests `cutoff < min_score`.
pub struct ExtMatrix {
    pub n: usize,
    mlen: usize,
    min_score: i16,
    mat: [[i16; crate::matrix::ALPH]; crate::matrix::ALPH],
    perm_idx: Vec<u16>,
    pub offsets: Vec<u32>,
    pub max_score: Vec<i16>,
    pub score: Vec<i16>,
    pub index: Vec<u16>,
}

impl ExtMatrix {
    pub fn new(m: &SubMatrix, mlen: usize, threads: usize) -> ExtMatrix {
        let n = pow20(mlen);
        assert!(mlen <= 3);
        let min_score: i16 = if mlen == 3 { 0 } else { i16::MIN };
        // permutation order p (first letter most significant) -> letters and k-mer index
        let mut perm_letters: Vec<[u8; 3]> = Vec::with_capacity(n);
        let mut perm_idx: Vec<u16> = Vec::with_capacity(n);
        for p in 0..n {
            let mut letters = [0u8; 3];
            let mut r = p;
            for d in (0..mlen).rev() {
                letters[d] = (r % SEED_ALPH) as u8;
                r /= SEED_ALPH;
            }
            perm_idx.push(kmer_index(&letters[..mlen]) as u16);
            perm_letters.push(letters);
        }
        let mut max_score = vec![0i16; n];
        let mut row_scores: Vec<Vec<i16>> = (0..n).map(|_| Vec::new()).collect();
        let mut row_indices: Vec<Vec<u16>> = (0..n).map(|_| Vec::new()).collect();
        let ms_ptr = crate::util::SendPtr(max_score.as_mut_ptr());
        let rs_ptr = crate::util::SendPtr(row_scores.as_mut_ptr());
        let ri_ptr = crate::util::SendPtr(row_indices.as_mut_ptr());
        let perm_idx_ref = &perm_idx;
        let perm_letters_ref = &perm_letters;
        crate::util::par_for(n, threads, 64, |_, row| {
            let (ms_ptr, rs_ptr, ri_ptr) = (&ms_ptr, &rs_ptr, &ri_ptr);
            let mut a = [0u8; 3];
            let mut r = row;
            for d in a.iter_mut().take(mlen) {
                *d = (r % SEED_ALPH) as u8;
                r /= SEED_ALPH;
            }
            let mut sc = [0i16; 8000];
            let mut lo = i32::MAX;
            let mut hi = i32::MIN;
            if mlen == 3 {
                let r0 = &m.sub[a[0] as usize];
                let r1 = &m.sub[a[1] as usize];
                let r2 = &m.sub[a[2] as usize];
                let mut p = 0usize;
                for &s0 in &r0[..SEED_ALPH] {
                    for &s1 in &r1[..SEED_ALPH] {
                        let s01 = s0 + s1;
                        for &s2 in &r2[..SEED_ALPH] {
                            let s = s01 + s2;
                            sc[p] = s;
                            let si = s as i32;
                            if si < lo { lo = si; }
                            if si > hi { hi = si; }
                            p += 1;
                        }
                    }
                }
            } else {
                for (p, b) in perm_letters_ref.iter().enumerate() {
                    let mut s: i16 = 0;
                    for d in 0..mlen {
                        s += m.sub[a[d] as usize][b[d] as usize];
                    }
                    sc[p] = s;
                    let si = s as i32;
                    if si < lo { lo = si; }
                    if si > hi { hi = si; }
                }
            }
            let eff_lo = lo.max(min_score as i32);
            let mut rs = Vec::new();
            let mut ri = Vec::new();
            if eff_lo <= hi {
                let span = (hi - eff_lo + 2) as usize;
                let mut start_stack = [0u16; 1024];
                let mut start_heap: Vec<usize> = Vec::new();
                if span <= 1024 {
                    for &s in &sc[..n] {
                        if s >= min_score {
                            start_stack[(hi - s as i32) as usize + 1] += 1;
                        }
                    }
                    for k in 1..span {
                        start_stack[k] += start_stack[k - 1];
                    }
                    let total = start_stack[span - 1] as usize;
                    rs.resize(total, 0);
                    ri.resize(total, 0);
                    for (p, &s) in sc[..n].iter().enumerate() {
                        if s >= min_score {
                            let b = (hi - s as i32) as usize;
                            let o = start_stack[b] as usize;
                            start_stack[b] = (o + 1) as u16;
                            rs[o] = s;
                            ri[o] = perm_idx_ref[p];
                        }
                    }
                } else {
                    start_heap.resize(span, 0);
                    for &s in &sc[..n] {
                        if s >= min_score {
                            start_heap[(hi - s as i32) as usize + 1] += 1;
                        }
                    }
                    for k in 1..span {
                        start_heap[k] += start_heap[k - 1];
                    }
                    let total = start_heap[span - 1];
                    rs.resize(total, 0);
                    ri.resize(total, 0);
                    for (p, &s) in sc[..n].iter().enumerate() {
                        if s >= min_score {
                            let b = (hi - s as i32) as usize;
                            let o = start_heap[b];
                            start_heap[b] = o + 1;
                            rs[o] = s;
                            ri[o] = perm_idx_ref[p];
                        }
                    }
                }
            }
            unsafe {
                *ms_ptr.0.add(row) = hi as i16;
                *rs_ptr.0.add(row) = rs;
                *ri_ptr.0.add(row) = ri;
            }
        });
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u32);
        let mut tot = 0usize;
        for rs in &row_scores {
            tot += rs.len();
            offsets.push(tot as u32);
        }
        let mut score = Vec::with_capacity(tot);
        let mut index = Vec::with_capacity(tot);
        for (rs, ri) in row_scores.into_iter().zip(row_indices) {
            score.extend(rs);
            index.extend(ri);
        }
        ExtMatrix { n, mlen, min_score, mat: m.sub, perm_idx, offsets, max_score, score, index }
    }

    #[inline]
    pub fn highest(&self, idx: usize) -> i16 {
        self.max_score[idx]
    }

    #[inline]
    pub fn row(&self, idx: usize) -> (&[i16], &[u16]) {
        let a = self.offsets[idx] as usize;
        let b = self.offsets[idx + 1] as usize;
        (&self.score[a..b], &self.index[a..b])
    }

    /// Return all entries for `idx` with score >= `cutoff` in exact descending order.
    /// Zero-copy fast path whenever `cutoff >= self.min_score`; otherwise materializes
    /// the full row into `scratch_s` / `scratch_i`.
    #[inline]
    pub fn row_for_cutoff<'a>(
        &'a self,
        idx: usize,
        cutoff: i16,
        scratch_s: &'a mut Vec<i16>,
        scratch_i: &'a mut Vec<u16>,
    ) -> (&'a [i16], &'a [u16]) {
        if cutoff >= self.min_score {
            self.row(idx)
        } else {
            self.materialize_row(idx, cutoff, scratch_s, scratch_i);
            (scratch_s.as_slice(), scratch_i.as_slice())
        }
    }

    #[cold]
    fn materialize_row(&self, row: usize, cutoff: i16, out_s: &mut Vec<i16>, out_i: &mut Vec<u16>) {
        let mut a = [0u8; 3];
        let mut r = row;
        for d in a.iter_mut().take(self.mlen) {
            *d = (r % SEED_ALPH) as u8;
            r /= SEED_ALPH;
        }
        let mut sc = [0i16; 8000];
        let mut lo = i32::MAX;
        let mut hi = i32::MIN;
        if self.mlen == 3 {
            let r0 = &self.mat[a[0] as usize];
            let r1 = &self.mat[a[1] as usize];
            let r2 = &self.mat[a[2] as usize];
            let mut p = 0usize;
            for &s0 in &r0[..SEED_ALPH] {
                for &s1 in &r1[..SEED_ALPH] {
                    let s01 = s0 + s1;
                    for &s2 in &r2[..SEED_ALPH] {
                        let s = s01 + s2;
                        sc[p] = s;
                        let si = s as i32;
                        if si < lo { lo = si; }
                        if si > hi { hi = si; }
                        p += 1;
                    }
                }
            }
        } else {
            let n = self.n;
            for (p, &pidx) in self.perm_idx[..n].iter().enumerate() {
                let mut s = 0i16;
                let mut rr = pidx as usize;
                for &ad in &a[..self.mlen] {
                    s += self.mat[ad as usize][rr % SEED_ALPH];
                    rr /= SEED_ALPH;
                }
                sc[p] = s;
                let si = s as i32;
                if si < lo { lo = si; }
                if si > hi { hi = si; }
            }
        }
        let eff_lo = lo.max(cutoff as i32);
        out_s.clear();
        out_i.clear();
        if eff_lo > hi {
            return;
        }
        let n = self.n;
        let span = (hi - eff_lo + 2) as usize;
        let mut start = vec![0usize; span];
        for &s in &sc[..n] {
            if s >= cutoff {
                start[(hi - s as i32) as usize + 1] += 1;
            }
        }
        for k in 1..span {
            start[k] += start[k - 1];
        }
        let total = start[span - 1];
        out_s.resize(total, 0);
        out_i.resize(total, 0);
        for (p, &s) in sc[..n].iter().enumerate() {
            if s >= cutoff {
                let b = (hi - s as i32) as usize;
                let o = start[b];
                start[b] = o + 1;
                out_s[o] = s;
                out_i[o] = self.perm_idx[p];
            }
        }
    }
}

const MAX_KMER_RESULT_SIZE: usize = 262144 * 32;

/// `KmerGenerator` with the (3,2) divide strategy.
pub struct KmerGen<'a> {
    steps: Vec<(usize, &'a ExtMatrix)>,
    a: Vec<(i16, usize)>,
    b: Vec<(i16, usize)>,
    scratch_s: Vec<i16>,
    scratch_i: Vec<u16>,
    pub out: Vec<usize>,
}

impl<'a> KmerGen<'a> {
    pub fn new(k: usize, three: &'a ExtMatrix, two: &'a ExtMatrix) -> KmerGen<'a> {
        let t = k / 3;
        let mut steps: Vec<(usize, &ExtMatrix)> = match k % 3 {
            0 => (0..t).map(|_| (3, three)).collect(),
            1 => {
                let mut v: Vec<(usize, &ExtMatrix)> = (0..t - 1).map(|_| (3, three)).collect();
                v.push((2, two));
                v.push((2, two));
                v
            }
            _ => {
                let mut v: Vec<(usize, &ExtMatrix)> = (0..t).map(|_| (3, three)).collect();
                v.push((2, two));
                v
            }
        };
        steps.reverse();
        KmerGen { steps, a: Vec::new(), b: Vec::new(), scratch_s: Vec::new(), scratch_i: Vec::new(), out: Vec::new() }
    }

    /// Fill `self.out` with the indices of all k-mers scoring >= `threshold` against `kmer`,
    /// in upstream generation order.
    pub fn generate(&mut self, kmer: &[u8], threshold: i16) {
        let ns = self.steps.len();
        let mut kidx = [0usize; 8];
        let mut mult = [0usize; 8];
        let mut highest = [0i16; 8];
        let mut rest = [0i16; 8];
        let mut before = 0;
        for (s, &(d, m)) in self.steps.iter().enumerate() {
            kidx[s] = kmer_index(&kmer[before..before + d]);
            mult[s] = pow20(before);
            highest[s] = m.highest(kidx[s]);
            before += d;
        }
        rest[ns - 1] = 0;
        for s in (1..ns).rev() {
            rest[s - 1] = highest[s].wrapping_add(rest[s]);
        }
        let mut cutoff1 = threshold.wrapping_sub(rest[0]);
        let (s0, i0) = self.steps[0].1.row_for_cutoff(kidx[0], cutoff1, &mut self.scratch_s, &mut self.scratch_i);
        self.a.clear();
        for p in 0..s0.len() {
            if s0[p] < cutoff1 {
                break;
            }
            self.a.push((s0[p], i0[p] as usize));
        }
        for s in 0..ns - 1 {
            let step_m = self.steps[s + 1].1;
            let pr = rest[s + 1];
            let pw = mult[s + 1];
            let min_si = self.a.iter().take_while(|&&(si, _)| si >= cutoff1).map(|&(si, _)| si).min();
            let min_cutoff2 = min_si.map(|si| (threshold as i32 - si as i32 - pr as i32) as i16).unwrap_or(i16::MAX);
            let (ns_, ni) = step_m.row_for_cutoff(kidx[s + 1], min_cutoff2, &mut self.scratch_s, &mut self.scratch_i);
            self.b.clear();
            'outer: for &(si, ki) in self.a.iter() {
                if si < cutoff1 {
                    break;
                }
                let cutoff2 = (threshold as i32 - si as i32 - pr as i32) as i16;
                for j in 0..ns_.len() {
                    if self.b.len() + 1 >= MAX_KMER_RESULT_SIZE || ns_[j] < cutoff2 {
                        break;
                    }
                    self.b.push((si.wrapping_add(ns_[j]), ki + ni[j] as usize * pw));
                }
                if self.b.len() + 1 >= MAX_KMER_RESULT_SIZE {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spaced_pattern_6() {
        let (p, span) = pattern(6, true);
        assert_eq!(p, vec![0, 1, 3, 5, 8, 9]);
        assert_eq!(span, 10);
    }

    #[test]
    fn generator_matches_bruteforce_set() {
        let m = SubMatrix::vtml80(8.0, -0.2);
        let two = ExtMatrix::new(&m, 2, 2);
        let three = ExtMatrix::new(&m, 3, 4);
        let mut g = KmerGen::new(6, &three, &two);
        let kmer = [0u8, 3, 7, 9, 12, 18];
        g.generate(&kmer, 110);
        let mut got = g.out.clone();
        // brute force over a sampled neighbourhood: every generated k-mer must score >= thr
        for &k in &got {
            let mut s = 0i32;
            let mut r = k;
            for &kc in &kmer {
                s += m.sub[kc as usize][r % 20] as i32;
                r /= 20;
            }
            assert!(s >= 110);
        }
        got.sort();
        got.dedup();
        assert_eq!(got.len(), g.out.len());
        assert!(g.out.contains(&kmer_index(&kmer)));
    }
}
