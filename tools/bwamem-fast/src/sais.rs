//! Suffix array by induced sorting (SA-IS, Nong-Zhang-Chan 2009).
//! The reduced problem lives inside the output array (no extra n-sized
//! buffers), indices are u32 or u64.

pub trait Idx: Copy + Eq {
    const EMPTY: Self;
    fn from_usize(u: usize) -> Self;
    fn to_usize(self) -> usize;
}
impl Idx for u32 {
    const EMPTY: u32 = u32::MAX;
    #[inline(always)]
    fn from_usize(u: usize) -> u32 {
        u as u32
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}
impl Idx for u64 {
    const EMPTY: u64 = u64::MAX;
    #[inline(always)]
    fn from_usize(u: usize) -> u64 {
        u as u64
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

trait Text {
    fn len(&self) -> usize;
    fn at(&self, i: usize) -> usize;
}

/// Level 0: 2-bit codes plus a virtual unique smallest sentinel at the end.
struct Codes<'a>(&'a [u8]);
impl Text for Codes<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len() + 1
    }
    #[inline(always)]
    fn at(&self, i: usize) -> usize {
        if i == self.0.len() {
            0
        } else {
            self.0[i] as usize + 1
        }
    }
}
struct Names<'a, I>(&'a [I]);
impl<I: Idx> Text for Names<'_, I> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len()
    }
    #[inline(always)]
    fn at(&self, i: usize) -> usize {
        self.0[i].to_usize()
    }
}

struct Bits(Vec<u64>);
impl Bits {
    fn new(n: usize) -> Bits {
        Bits(vec![0; n.div_ceil(64)])
    }
    #[inline(always)]
    fn get(&self, i: usize) -> bool {
        (self.0[i >> 6] >> (i & 63)) & 1 != 0
    }
    #[inline(always)]
    fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1 << (i & 63);
    }
}

/// Suffix array of `codes` (values 0..=3) with a sentinel: `sa` must have
/// length codes.len() + 1; sa[0] == codes.len() on return.
pub fn suffix_array<I: Idx>(codes: &[u8], sa: &mut [I]) {
    assert_eq!(sa.len(), codes.len() + 1);
    sais(&Codes(codes), sa, 5);
}

fn buckets<T: Text>(t: &T, k: usize, end: bool) -> Vec<usize> {
    let mut b = vec![0usize; k];
    for i in 0..t.len() {
        b[t.at(i)] += 1;
    }
    let mut sum = 0;
    for x in b.iter_mut() {
        sum += *x;
        *x = if end { sum } else { sum - *x };
    }
    b
}

fn induce<T: Text, I: Idx>(t: &T, sa: &mut [I], st: &Bits, k: usize) {
    let n = t.len();
    let mut b = buckets(t, k, false);
    for i in 0..n {
        let j = sa[i];
        if j != I::EMPTY {
            let j = j.to_usize();
            if j > 0 && !st.get(j - 1) {
                let c = t.at(j - 1);
                sa[b[c]] = I::from_usize(j - 1);
                b[c] += 1;
            }
        }
    }
    let mut b = buckets(t, k, true);
    for i in (0..n).rev() {
        let j = sa[i];
        if j != I::EMPTY {
            let j = j.to_usize();
            if j > 0 && st.get(j - 1) {
                let c = t.at(j - 1);
                b[c] -= 1;
                sa[b[c]] = I::from_usize(j - 1);
            }
        }
    }
}

fn sais<T: Text, I: Idx>(t: &T, sa: &mut [I], k: usize) {
    let n = t.len();
    if n == 1 {
        sa[0] = I::from_usize(0);
        return;
    }
    // S/L types; the last symbol (unique minimum) is S
    let mut st = Bits::new(n);
    st.set(n - 1);
    for i in (0..n - 1).rev() {
        let (a, b) = (t.at(i), t.at(i + 1));
        if a < b || (a == b && st.get(i + 1)) {
            st.set(i);
        }
    }
    let is_lms = |st: &Bits, i: usize| i > 0 && st.get(i) && !st.get(i - 1);
    // stage 1: sort LMS substrings
    sa.fill(I::EMPTY);
    {
        let mut b = buckets(t, k, true);
        for i in (1..n).rev() {
            if is_lms(&st, i) {
                let c = t.at(i);
                b[c] -= 1;
                sa[b[c]] = I::from_usize(i);
            }
        }
    }
    induce(t, sa, &st, k);
    let mut n1 = 0;
    for i in 0..n {
        let j = sa[i];
        if j != I::EMPTY && is_lms(&st, j.to_usize()) {
            sa[n1] = j;
            n1 += 1;
        }
    }
    // name LMS substrings
    for x in sa[n1..].iter_mut() {
        *x = I::EMPTY;
    }
    let mut name = 0usize;
    let mut prev = usize::MAX;
    for i in 0..n1 {
        let pos = sa[i].to_usize();
        let mut diff = prev == usize::MAX;
        if !diff {
            let mut d = 0;
            loop {
                let (a, b) = (pos + d, prev + d);
                if a >= n || b >= n || t.at(a) != t.at(b) || st.get(a) != st.get(b) {
                    diff = true;
                    break;
                }
                if d > 0 && (is_lms(&st, a) || is_lms(&st, b)) {
                    diff = !(is_lms(&st, a) && is_lms(&st, b));
                    break;
                }
                d += 1;
            }
        }
        if diff {
            name += 1;
            prev = pos;
        }
        sa[n1 + pos / 2] = I::from_usize(name - 1);
    }
    let mut j = n;
    for i in (n1..n).rev() {
        if sa[i] != I::EMPTY {
            j -= 1;
            sa[j] = sa[i];
        }
    }
    // stage 2: sort the reduced string (stored in sa[n - n1 ..])
    {
        let (lo, hi) = sa.split_at_mut(n1);
        let s1 = &mut hi[n - 2 * n1..];
        if name < n1 {
            sais(&Names(&*s1), lo, name);
        } else {
            for i in 0..n1 {
                lo[s1[i].to_usize()] = I::from_usize(i);
            }
        }
        // LMS positions in text order, then map ranks to positions
        let mut j = 0;
        for i in 1..n {
            if is_lms(&st, i) {
                s1[j] = I::from_usize(i);
                j += 1;
            }
        }
        for x in lo.iter_mut() {
            *x = s1[x.to_usize()];
        }
    }
    // stage 3: induce the full order from the sorted LMS suffixes
    for x in sa[n1..].iter_mut() {
        *x = I::EMPTY;
    }
    let mut b = buckets(t, k, true);
    for i in (0..n1).rev() {
        let j = sa[i].to_usize();
        sa[i] = I::EMPTY;
        let c = t.at(j);
        b[c] -= 1;
        sa[b[c]] = I::from_usize(j);
    }
    induce(t, sa, &st, k);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::hash_64;

    fn naive(t: &[u8]) -> Vec<u32> {
        let n = t.len();
        let mut v: Vec<u32> = (0..=n as u32).collect();
        v.sort_by(|&a, &b| t[a as usize..].cmp(&t[b as usize..]));
        v
    }

    #[test]
    fn sais_matches_naive() {
        let mut seed = 3u64;
        for it in 0..400 {
            let n = (hash_64(seed) % 300) as usize;
            seed += 1;
            let alpha = 1 + (it % 4) as u64;
            let t: Vec<u8> = (0..n)
                .map(|i| {
                    seed = hash_64(seed);
                    if it % 5 == 0 { (i % 3) as u8 } else { (seed % alpha) as u8 }
                })
                .collect();
            let mut sa = vec![0u32; n + 1];
            suffix_array(&t, &mut sa);
            assert_eq!(sa, naive(&t), "iter {} n {}", it, n);
            let mut sa64 = vec![0u64; n + 1];
            suffix_array(&t, &mut sa64);
            assert!(sa64.iter().zip(&sa).all(|(a, b)| *a == *b as u64));
        }
    }
}
