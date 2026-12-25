#[derive(Clone, Debug)]
pub struct FpStore {
    pub words_per_fp: usize,
    pub data: Vec<u64>,
    pub popcounts: Vec<u32>,
    pub ids: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnnHit {
    pub idx: usize,
    pub score: f64,
}

#[derive(Clone, Debug)]
pub struct PairHit {
    pub i: usize,
    pub j: usize,
    pub score: f64,
}

#[derive(Clone, Debug)]
pub struct TanimotoSummary {
    pub n_queries: usize,
    pub n_targets: usize,
    pub pairs_evaluated: u64,
    pub hits_above_threshold: u64,
    pub score_sum: f64,
    pub checksum: u64,
    pub max_score: f64,
}

impl FpStore {
    pub fn new(n_bits: usize) -> Result<Self, String> {
        if n_bits != 1024 && n_bits != 2048 {
            return Err(format!("unsupported bit length {n_bits}; expected 1024 or 2048"));
        }
        Ok(Self {
            words_per_fp: n_bits / 64,
            data: Vec::new(),
            popcounts: Vec::new(),
            ids: Vec::new(),
        })
    }

    pub fn push(&mut self, id: String, words: &[u64]) {
        debug_assert_eq!(words.len(), self.words_per_fp);
        let pop: u32 = words.iter().map(|w| w.count_ones()).sum();
        self.data.extend_from_slice(words);
        self.popcounts.push(pop);
        self.ids.push(id);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn row(&self, idx: usize) -> &[u64] {
        let start = idx * self.words_per_fp;
        &self.data[start..start + self.words_per_fp]
    }

    pub fn row_to_hex(&self, idx: usize) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let words = self.row(idx);
        let mut s = String::with_capacity(words.len() * 16);
        for &w in words {
            for shift in (0..64).step_by(4).rev() {
                let nib = ((w >> shift) & 0xf) as usize;
                s.push(HEX[nib] as char);
            }
        }
        s
    }

    pub fn from_hex_str(id: String, hex: &str, expected_bits: usize) -> Result<(String, Vec<u64>), String> {
        let expected_hex = expected_bits / 4;
        let h = hex.trim();
        if h.len() != expected_hex {
            return Err(format!(
                "fingerprint '{id}' has {len} hex chars; expected {expected_hex} for {expected_bits}-bit",
                len = h.len()
            ));
        }
        let words_len = expected_bits / 64;
        let mut words = Vec::with_capacity(words_len);
        for w in 0..words_len {
            let slice = &h[w * 16..(w + 1) * 16];
            let val = u64::from_str_radix(slice, 16)
                .map_err(|_| format!("invalid hex in fingerprint '{id}'"))?;
            words.push(val);
        }
        Ok((id, words))
    }

    pub fn synthetic(count: usize, n_bits: usize, seed: u64) -> Result<Self, String> {
        let mut store = Self::new(n_bits)?;
        let wlen = store.words_per_fp;
        let mut state = seed.wrapping_add(0xa5a5_5a5a_f0f0_0f0f);
        let mut buf = vec![0u64; wlen];
        for i in 0..count {
            for slot in &mut buf {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let r1 = z ^ (z >> 31);
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z2 = state;
                z2 = (z2 ^ (z2 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z2 = (z2 ^ (z2 >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let r2 = z2 ^ (z2 >> 31);
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z3 = state;
                z3 = (z3 ^ (z3 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z3 = (z3 ^ (z3 >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let r3 = z3 ^ (z3 >> 31);
                *slot = r1 & r2 & r3;
            }
            store.push(format!("FP_{i:06}"), &buf);
        }
        Ok(store)
    }
}

#[inline(always)]
fn popcnt_and_scalar(a: &[u64], b: &[u64]) -> u32 {
    let mut s0 = 0u32;
    let mut s1 = 0u32;
    let mut s2 = 0u32;
    let mut s3 = 0u32;
    let mut i = 0;
    let n = a.len();
    while i + 4 <= n {
        s0 += (a[i] & b[i]).count_ones();
        s1 += (a[i + 1] & b[i + 1]).count_ones();
        s2 += (a[i + 2] & b[i + 2]).count_ones();
        s3 += (a[i + 3] & b[i + 3]).count_ones();
        i += 4;
    }
    let mut s = s0 + s1 + s2 + s3;
    while i < n {
        s += (a[i] & b[i]).count_ones();
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn popcnt_and_16_hw(a: &[u64; 16], b: &[u64; 16]) -> u32 {
    let mut s0 = 0u32;
    let mut s1 = 0u32;
    let mut s2 = 0u32;
    let mut s3 = 0u32;
    let mut i = 0;
    while i < 16 {
        s0 += (a[i] & b[i]).count_ones();
        s1 += (a[i + 1] & b[i + 1]).count_ones();
        s2 += (a[i + 2] & b[i + 2]).count_ones();
        s3 += (a[i + 3] & b[i + 3]).count_ones();
        i += 4;
    }
    s0 + s1 + s2 + s3
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn popcnt_and_32_hw(a: &[u64; 32], b: &[u64; 32]) -> u32 {
    let mut s0 = 0u32;
    let mut s1 = 0u32;
    let mut s2 = 0u32;
    let mut s3 = 0u32;
    let mut i = 0;
    while i < 32 {
        s0 += (a[i] & b[i]).count_ones();
        s1 += (a[i + 1] & b[i + 1]).count_ones();
        s2 += (a[i + 2] & b[i + 2]).count_ones();
        s3 += (a[i + 3] & b[i + 3]).count_ones();
        i += 4;
    }
    s0 + s1 + s2 + s3
}

#[inline(always)]
fn tanimoto_from_inter(inter: u32, pop_a: u32, pop_b: u32) -> f64 {
    let union = pop_a + pop_b - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

#[inline]
pub fn has_hw_popcnt() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("popcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
fn popcnt_and_dispatch(a: &[u64], b: &[u64], use_hw: bool) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if use_hw {
            if let (Ok(aa), Ok(bb)) = (<&[u64; 32]>::try_from(a), <&[u64; 32]>::try_from(b)) {
                return unsafe { popcnt_and_32_hw(aa, bb) };
            }
            if let (Ok(aa), Ok(bb)) = (<&[u64; 16]>::try_from(a), <&[u64; 16]>::try_from(b)) {
                return unsafe { popcnt_and_16_hw(aa, bb) };
            }
        }
    }
    let _ = use_hw;
    popcnt_and_scalar(a, b)
}

#[inline]
pub fn tanimoto_scalar_ref(a: &[u64], b: &[u64]) -> f64 {
    let mut inter = 0u32;
    let mut union = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        inter += (x & y).count_ones();
        union += (x | y).count_ones();
    }
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

#[inline]
fn hit_better(a: KnnHit, b: KnnHit) -> bool {
    match a.score.total_cmp(&b.score) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => a.idx < b.idx,
    }
}

fn insert_topk(top: &mut Vec<KnnHit>, k: usize, cand: KnnHit) {
    if k == 0 {
        return;
    }
    if top.len() == k && !hit_better(cand, top[k - 1]) {
        return;
    }
    let mut pos = top.len();
    while pos > 0 && hit_better(cand, top[pos - 1]) {
        pos -= 1;
    }
    top.insert(pos, cand);
    if top.len() > k {
        top.pop();
    }
}

#[inline]
fn quantize_score(score: f64) -> u64 {
    (score * 1_000_000.0).round() as u64
}

pub fn tanimoto_summary(
    queries: &FpStore,
    targets: &FpStore,
    self_mode: bool,
    include_self: bool,
    threshold: f64,
    threads: usize,
) -> TanimotoSummary {
    let nq = queries.len();
    let nt = targets.len();
    let w = queries.words_per_fp;
    let t = threads.max(1).min(nq.max(1));
    let use_hw = has_hw_popcnt();

    let chunk_size = nq.div_ceil(t);
    let partials: Vec<(u64, u64, f64, u64, f64)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t);
        for tid in 0..t {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(nq);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut pairs = 0u64;
                let mut hits = 0u64;
                let mut sum = 0.0f64;
                let mut csum = 0u64;
                let mut max_s = 0.0f64;

                for i in start..end {
                    let qi = &queries.data[i * w..(i + 1) * w];
                    let pq = queries.popcounts[i];
                    let j_start = if self_mode {
                        if include_self {
                            i
                        } else {
                            i + 1
                        }
                    } else {
                        0
                    };
                    for j in j_start..nt {
                        let tj = &targets.data[j * w..(j + 1) * w];
                        let pt = targets.popcounts[j];
                        let inter = popcnt_and_dispatch(qi, tj, use_hw);
                        let score = tanimoto_from_inter(inter, pq, pt);
                        pairs += 1;
                        sum += score;
                        csum = csum.wrapping_add(
                            quantize_score(score)
                                .wrapping_mul((i as u64).wrapping_mul(1315423911) ^ (j as u64 + 1)),
                        );
                        if score > max_s {
                            max_s = score;
                        }
                        if score >= threshold {
                            hits += 1;
                        }
                    }
                }
                (pairs, hits, sum, csum, max_s)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut pairs_evaluated = 0u64;
    let mut hits_above_threshold = 0u64;
    let mut score_sum = 0.0f64;
    let mut checksum = 0u64;
    let mut max_score = 0.0f64;
    for (p, h, s, c, m) in partials {
        pairs_evaluated += p;
        hits_above_threshold += h;
        score_sum += s;
        checksum = checksum.wrapping_add(c);
        if m > max_score {
            max_score = m;
        }
    }

    TanimotoSummary {
        n_queries: nq,
        n_targets: nt,
        pairs_evaluated,
        hits_above_threshold,
        score_sum,
        checksum,
        max_score,
    }
}

pub fn tanimoto_pairs(
    queries: &FpStore,
    targets: &FpStore,
    self_mode: bool,
    include_self: bool,
    threshold: f64,
    threads: usize,
) -> Vec<PairHit> {
    let nq = queries.len();
    let nt = targets.len();
    let w = queries.words_per_fp;
    let t = threads.max(1).min(nq.max(1));
    let use_hw = has_hw_popcnt();

    let chunk_size = nq.div_ceil(t);
    let chunks: Vec<Vec<PairHit>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t);
        for tid in 0..t {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(nq);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                for i in start..end {
                    let qi = &queries.data[i * w..(i + 1) * w];
                    let pq = queries.popcounts[i];
                    let j_start = if self_mode {
                        if include_self {
                            i
                        } else {
                            i + 1
                        }
                    } else {
                        0
                    };
                    for j in j_start..nt {
                        let tj = &targets.data[j * w..(j + 1) * w];
                        let pt = targets.popcounts[j];
                        let inter = popcnt_and_dispatch(qi, tj, use_hw);
                        let score = tanimoto_from_inter(inter, pq, pt);
                        if score >= threshold {
                            local.push(PairHit { i, j, score });
                        }
                    }
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for c in chunks {
        out.extend(c);
    }
    out
}

pub fn knn_search(
    queries: &FpStore,
    targets: &FpStore,
    k: usize,
    self_mode: bool,
    include_self: bool,
    threshold: f64,
    threads: usize,
) -> Vec<Vec<KnnHit>> {
    let nq = queries.len();
    let nt = targets.len();
    let w = queries.words_per_fp;
    let t = threads.max(1).min(nq.max(1));
    let use_hw = has_hw_popcnt();

    let chunk_size = nq.div_ceil(t);
    let chunks: Vec<Vec<Vec<KnnHit>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t);
        for tid in 0..t {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(nq);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut rows = Vec::with_capacity(end - start);
                for i in start..end {
                    let qi = &queries.data[i * w..(i + 1) * w];
                    let pq = queries.popcounts[i];
                    let mut top: Vec<KnnHit> = Vec::with_capacity(k + 1);
                    for j in 0..nt {
                        if self_mode && !include_self && i == j {
                            continue;
                        }
                        let tj = &targets.data[j * w..(j + 1) * w];
                        let pt = targets.popcounts[j];
                        let inter = popcnt_and_dispatch(qi, tj, use_hw);
                        let score = tanimoto_from_inter(inter, pq, pt);
                        if score >= threshold {
                            insert_topk(&mut top, k, KnnHit { idx: j, score });
                        }
                    }
                    rows.push(top);
                }
                rows
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut out = Vec::with_capacity(nq);
    for c in chunks {
        out.extend(c);
    }
    out
}

pub fn tanimoto_matrix_ref(store: &FpStore, include_self: bool) -> Vec<PairHit> {
    let n = store.len();
    let mut out = Vec::new();
    for i in 0..n {
        let j_start = if include_self { i } else { i + 1 };
        for j in j_start..n {
            let score = tanimoto_scalar_ref(store.row(i), store.row(j));
            out.push(PairHit { i, j, score });
        }
    }
    out
}

pub fn knn_search_ref(store: &FpStore, k: usize, include_self: bool, threshold: f64) -> Vec<Vec<KnnHit>> {
    let n = store.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut cands = Vec::with_capacity(n);
        for j in 0..n {
            if !include_self && i == j {
                continue;
            }
            let score = tanimoto_scalar_ref(store.row(i), store.row(j));
            if score >= threshold {
                cands.push(KnnHit { idx: j, score });
            }
        }
        cands.sort_by(|a, b| match b.score.total_cmp(&a.score) {
            std::cmp::Ordering::Equal => a.idx.cmp(&b.idx),
            other => other,
        });
        cands.truncate(k);
        out.push(cands);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_tanimoto_parity_1024_and_2048() {
        for bits in [1024usize, 2048usize] {
            let store = FpStore::synthetic(128, bits, 1337).unwrap();
            let ref_pairs = tanimoto_matrix_ref(&store, true);
            let fast_1 = tanimoto_pairs(&store, &store, true, true, 0.0, 1);
            let fast_8 = tanimoto_pairs(&store, &store, true, true, 0.0, 8);
            assert_eq!(ref_pairs.len(), fast_1.len());
            assert_eq!(fast_1.len(), fast_8.len());
            for ((r, f1), f8) in ref_pairs.iter().zip(fast_1.iter()).zip(fast_8.iter()) {
                assert_eq!((r.i, r.j), (f1.i, f1.j));
                assert_eq!((r.i, r.j), (f8.i, f8.j));
                assert_eq!(r.score.to_bits(), f1.score.to_bits());
                assert_eq!(f1.score.to_bits(), f8.score.to_bits());
            }
        }
    }

    #[test]
    fn exact_knn_parity_and_tie_break() {
        let mut store = FpStore::new(2048).unwrap();
        let mut fp_a = [0u64; 32];
        fp_a[0] = 0b1111;
        let mut fp_b = [0u64; 32];
        fp_b[0] = 0b0111;
        store.push("a".into(), &fp_a);
        store.push("b1".into(), &fp_b);
        store.push("b2".into(), &fp_b);
        store.push("b3".into(), &fp_b);
        let hits = knn_search(&store, &store, 2, true, false, 0.0, 4);
        assert_eq!(hits[0][0].idx, 1);
        assert_eq!(hits[0][1].idx, 2);

        let syn = FpStore::synthetic(160, 2048, 42).unwrap();
        let r = knn_search_ref(&syn, 10, false, 0.0);
        let f1 = knn_search(&syn, &syn, 10, true, false, 0.0, 1);
        let f8 = knn_search(&syn, &syn, 10, true, false, 0.0, 8);
        let f16 = knn_search(&syn, &syn, 10, true, false, 0.0, 16);
        assert_eq!(r, f1);
        assert_eq!(f1, f8);
        assert_eq!(f8, f16);
    }

    #[test]
    fn summary_multithread_determinism() {
        let store = FpStore::synthetic(256, 2048, 99).unwrap();
        let s1 = tanimoto_summary(&store, &store, true, false, 0.1, 1);
        let s8 = tanimoto_summary(&store, &store, true, false, 0.1, 8);
        let s16 = tanimoto_summary(&store, &store, true, false, 0.1, 16);
        assert_eq!(s1.pairs_evaluated, s8.pairs_evaluated);
        assert_eq!(s8.pairs_evaluated, s16.pairs_evaluated);
        assert_eq!(s1.hits_above_threshold, s8.hits_above_threshold);
        assert_eq!(s8.hits_above_threshold, s16.hits_above_threshold);
        assert_eq!(s1.checksum, s8.checksum);
        assert_eq!(s8.checksum, s16.checksum);
    }
}
