use crate::simd::lcp_extend;
use rayon::prelude::*;

const BLOOM16_BITS_SHIFT: u32 = 25; // 2^25 bits = 4 MiB (fits in L3 cache)
const BLOOM16_MASK: usize = (1usize << BLOOM16_BITS_SHIFT) - 1;
const BLOOM16_WORDS: usize = 1usize << (BLOOM16_BITS_SHIFT - 6);

/// Fast parallel suffix array + parallel Kasai LCP + ISA + BWT + k-mer bucket + 16-mer Bloom index.
pub struct SuffixIndex {
    /// Reference text with contig separators (0x01) and trailing sentinel (0x00).
    pub text: Vec<u8>,
    /// Suffix array of length `text.len()`, `sa[0] == text.len() - 1` (the trailing 0x00).
    pub sa: Vec<u32>,
    /// Inverse suffix array: `isa[sa[i]] == i`.
    pub isa: Vec<u32>,
    /// Kasai LCP array of length `text.len() + 1`; `lcp[i] = lcp(sa[i-1], sa[i])`, `lcp[0] = 0`, `lcp[n] = 0`.
    pub lcp: Vec<u32>,
    /// Burrows-Wheeler Transform: `bwt[i] = if sa[i] == 0 { 0x01 } else { text[sa[i] - 1] }`.
    pub bwt: Vec<u8>,
    /// k-mer length for direct SA bucket lookup (`8` for small refs, `10` for >=256kb).
    pub kmer_k: usize,
    /// Direct SA range `(lo, hi)` for each pure-ACGT k-mer (half-open `[lo, hi)`).
    pub kmer_buckets: Vec<(u32, u32)>,
    /// 4 MiB 2-hash Bloom filter of all pure-ACGT 16-mers in `text` (active when `has_bloom16`).
    pub bloom16: Vec<u64>,
    pub has_bloom16: bool,
}

static ACGT_LUT: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'a' as usize] = 0;
    t[b'c' as usize] = 1;
    t[b'g' as usize] = 2;
    t[b't' as usize] = 3;
    t
};

static BUCKET3_LUT: [u8; 256] = {
    let mut t = [7u8; 256];
    let mut i = 0usize;
    while i <= 96 {
        t[i] = 0;
        i += 1;
    }
    t[b'a' as usize] = 1;
    t[b'b' as usize] = 2;
    t[b'c' as usize] = 3;
    t[100] = 4;
    t[101] = 4;
    t[102] = 4;
    t[b'g' as usize] = 5;
    i = 104;
    while i <= 115 {
        t[i] = 6;
        i += 1;
    }
    t
};

#[inline(always)]
pub fn acgt_code(b: u8) -> u8 {
    ACGT_LUT[b as usize]
}

#[inline(always)]
pub fn encode_kmer(slice: &[u8], k: usize) -> Option<usize> {
    if slice.len() < k {
        return None;
    }
    let mut code = 0usize;
    for &b in &slice[..k] {
        let c = ACGT_LUT[b as usize];
        if c >= 4 {
            return None;
        }
        code = (code << 2) | (c as usize);
    }
    Some(code)
}

#[inline(always)]
fn bloom16_hashes(kmer16: u32) -> (usize, usize) {
    let h1 = (kmer16.wrapping_mul(0x9E37_79B1) ^ (kmer16 >> 16)) as usize & BLOOM16_MASK;
    let h2 = (kmer16.wrapping_mul(0x85EB_CA6B) ^ (kmer16 >> 13)) as usize & BLOOM16_MASK;
    (h1, h2)
}

/// Strictly order-preserving 3-bit bucket code for any byte `b`:
/// `a < b` => `BUCKET3_LUT[a] <= BUCKET3_LUT[b]`, isolating `a`, `c`, `g`, `t` into distinct codes.
#[inline(always)]
fn bucket3(b: u8) -> usize {
    BUCKET3_LUT[b as usize] as usize
}

#[inline(always)]
fn load_u64_be(text: &[u8], pos: usize) -> u64 {
    let n = text.len();
    if pos + 8 <= n {
        let ptr = unsafe { text.as_ptr().add(pos) as *const [u8; 8] };
        u64::from_be_bytes(unsafe { *ptr })
    } else if pos >= n {
        0
    } else {
        let mut buf = [0u8; 8];
        let rem = n - pos;
        buf[..rem].copy_from_slice(&text[pos..]);
        u64::from_be_bytes(buf)
    }
}

/// Parallel suffix array builder using order-preserving 5-byte (32,768-bucket) MSD radix
/// partitioning + parallel in-bucket 8-byte key sorting with automatic SA-IS fallback for
/// pathological deep repeats.
fn build_sa_parallel(text: &[u8]) -> Vec<u32> {
    let n = text.len();
    if n < 131_072 || rayon::current_num_threads() <= 1 {
        // Still use fast bucket sort on single thread if large enough, else SA-IS
        if n < 65_536 {
            return sais_u8(text);
        }
    }

    const NUM_BKTS: usize = 32_768; // 8^5
    let num_threads = rayon::current_num_threads().max(1);
    let chunk_size = n.div_ceil(num_threads).max(32_768);

    // Check whether a bucket code has any ambiguous 3-bit digit (0, 4, 6, 7 -> can map >1 byte value).
    // If all 5 digits are in {1, 2, 3, 5} (a, b, c, g), bytes 0..5 are uniquely fixed, so we can
    // start comparing at byte offset 5; otherwise start at offset 0.
    #[inline(always)]
    fn bucket_fixed_prefix(bkt: usize) -> usize {
        for shift in (0..15).step_by(3) {
            let d = (bkt >> shift) & 7;
            if d == 0 || d == 4 || d == 6 || d == 7 {
                return 0;
            }
        }
        5
    }

    // Phase 1: Parallel histogram per chunk using rolling 15-bit 5-byte code
    let chunk_starts: Vec<usize> = (0..n).step_by(chunk_size).collect();
    let per_chunk_counts: Vec<Vec<u32>> = chunk_starts
        .par_iter()
        .map(|&start| {
            let end = (start + chunk_size).min(n);
            let mut cnt = vec![0u32; NUM_BKTS];
            let mut code = 0usize;
            for k in 0..4 {
                let b = if start + k < n { bucket3(text[start + k]) } else { 0 };
                code = (code << 3) | b;
            }
            let safe_end = end.min(n.saturating_sub(4));
            for pos in start..safe_end {
                code = ((code << 3) | bucket3(unsafe { *text.get_unchecked(pos + 4) })) & 0x7FFF;
                unsafe { *cnt.get_unchecked_mut(code) += 1 };
            }
            for pos in safe_end.max(start)..end {
                let b4 = if pos + 4 < n { bucket3(text[pos + 4]) } else { 0 };
                code = ((code << 3) | b4) & 0x7FFF;
                cnt[code] += 1;
            }
            cnt
        })
        .collect();

    // Global bucket offsets + per-chunk write cursors
    let mut bkt_offsets = vec![0usize; NUM_BKTS + 1];
    let mut total = 0usize;
    for b in 0..NUM_BKTS {
        bkt_offsets[b] = total;
        for c in &per_chunk_counts {
            total += c[b] as usize;
        }
    }
    bkt_offsets[NUM_BKTS] = total;

    // Check for pathological single huge bucket (> 1/4 of text, e.g. massive poly-N or poly-A)
    let max_bkt = (0..NUM_BKTS)
        .map(|b| bkt_offsets[b + 1] - bkt_offsets[b])
        .max()
        .unwrap_or(0);
    if max_bkt > (n / 4).max(262_144) {
        return sais_u8(text);
    }

    // Build per-chunk offsets as u32 (half the memory traffic of usize, L2-friendly)
    let mut chunk_bkt_offs: Vec<Vec<u32>> = vec![vec![0u32; NUM_BKTS]; chunk_starts.len()];
    for b in 0..NUM_BKTS {
        let mut off = bkt_offsets[b] as u32;
        for (ci, counts) in per_chunk_counts.iter().enumerate() {
            chunk_bkt_offs[ci][b] = off;
            off += counts[b];
        }
    }

    // Phase 2: Parallel scatter into `sa` using rolling 15-bit code (disjoint writes)
    let mut sa = vec![0u32; n];
    let sa_addr = sa.as_mut_ptr() as usize;
    chunk_starts
        .par_iter()
        .zip(chunk_bkt_offs.into_par_iter())
        .for_each(|(&start, mut offs)| {
            let end = (start + chunk_size).min(n);
            let ptr = sa_addr as *mut u32;
            let mut code = 0usize;
            for k in 0..4 {
                let b = if start + k < n { bucket3(text[start + k]) } else { 0 };
                code = (code << 3) | b;
            }
            let safe_end = end.min(n.saturating_sub(4));
            for pos in start..safe_end {
                code = ((code << 3) | bucket3(unsafe { *text.get_unchecked(pos + 4) })) & 0x7FFF;
                let dst = unsafe { *offs.get_unchecked(code) } as usize;
                unsafe {
                    *offs.get_unchecked_mut(code) = (dst + 1) as u32;
                    *ptr.add(dst) = pos as u32;
                }
            }
            for pos in safe_end.max(start)..end {
                let b4 = if pos + 4 < n { bucket3(text[pos + 4]) } else { 0 };
                code = ((code << 3) | b4) & 0x7FFF;
                let dst = offs[code] as usize;
                offs[code] = (dst + 1) as u32;
                unsafe {
                    *ptr.add(dst) = pos as u32;
                }
            }
        });

    // Phase 3: Parallel sort within each non-trivial bucket with hoisted per-thread scratch buffer
    let non_empty: Vec<(usize, usize, usize)> = (0..NUM_BKTS)
        .filter_map(|b| {
            let lo = bkt_offsets[b];
            let hi = bkt_offsets[b + 1];
            if hi - lo > 1 {
                Some((b, lo, hi))
            } else {
                None
            }
        })
        .collect();

    let fallback_triggered = std::sync::atomic::AtomicBool::new(false);
    non_empty.par_iter().for_each_init(
        || Vec::<(u64, u32)>::with_capacity(512),
        |pairs, &(b, lo, hi)| {
            if fallback_triggered.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let len = hi - lo;
            let base_off = bucket_fixed_prefix(b);
            let ptr = sa_addr as *mut u32;
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(lo), len) };
            pairs.clear();
            pairs.extend(
                slice
                    .iter()
                    .map(|&p| (load_u64_be(text, p as usize + base_off), p)),
            );
            if !sort_bucket_msd(pairs, text, base_off + 8, 0) {
                fallback_triggered.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            for (dst, &(_, p)) in slice.iter_mut().zip(pairs.iter()) {
                *dst = p;
            }
        },
    );

    if fallback_triggered.load(std::sync::atomic::Ordering::Relaxed) {
        return sais_u8(text);
    }
    sa
}

/// Sort `(key, pos)` slice by `key` and recursively refine equal-key ties by advancing 8 bytes.
/// Returns `false` if recursion depth exceeds 64 (512+ identical bytes in a large repeat run),
/// signaling caller to fall back cleanly to linear-time SA-IS.
fn sort_bucket_msd(pairs: &mut [(u64, u32)], text: &[u8], next_off: usize, depth: usize) -> bool {
    pairs.sort_unstable_by_key(|&(k, _)| k);
    let m = pairs.len();
    let mut i = 0;
    while i + 1 < m {
        let k = pairs[i].0;
        if pairs[i + 1].0 != k {
            i += 1;
            continue;
        }
        let mut j = i + 2;
        while j < m && pairs[j].0 == k {
            j += 1;
        }
        let run_len = j - i;
        if run_len == 2 {
            // Fast 2-element direct comparison with SIMD lcp_extend
            let p0 = pairs[i].1 as usize;
            let p1 = pairs[i + 1].1 as usize;
            let a = &text[(p0 + next_off).min(text.len())..];
            let b = &text[(p1 + next_off).min(text.len())..];
            let l = lcp_extend(a, b);
            let ca = if l < a.len() { a[l] } else { 0 };
            let cb = if l < b.len() { b[l] } else { 0 };
            if ca > cb {
                pairs.swap(i, i + 1);
            }
        } else if depth >= 32 {
            // Fallback for extreme tandem repeats: direct suffix comparison if tiny, else SA-IS
            if run_len <= 64 {
                pairs[i..j].sort_unstable_by(|a, b| {
                    let pa = (a.1 as usize + next_off).min(text.len());
                    let pb = (b.1 as usize + next_off).min(text.len());
                    let sa = &text[pa..];
                    let sb = &text[pb..];
                    let l = lcp_extend(sa, sb);
                    let ca = if l < sa.len() { sa[l] } else { 0 };
                    let cb = if l < sb.len() { sb[l] } else { 0 };
                    ca.cmp(&cb)
                });
            } else {
                return false;
            }
        } else {
            for item in &mut pairs[i..j] {
                item.0 = load_u64_be(text, item.1 as usize + next_off);
            }
            if !sort_bucket_msd(&mut pairs[i..j], text, next_off + 8, depth + 1) {
                return false;
            }
        }
        i = j;
    }
    true
}

impl SuffixIndex {
    pub fn build(mut text: Vec<u8>) -> Self {
        if *text.last().unwrap_or(&1) != 0 {
            text.push(0);
        }
        let n = text.len();
        assert!(n <= (i32::MAX as usize), "reference exceeds 2 GiB limit");

        let sa = build_sa_parallel(&text);

        // Parallel ISA fill (disjoint scatter: every sa[rank] is unique!)
        let mut isa = vec![0u32; n];
        let isa_addr = isa.as_mut_ptr() as usize;
        let num_threads = rayon::current_num_threads().max(1);
        let sa_chunk = n.div_ceil(num_threads).max(65_536);
        (0..n).into_par_iter().step_by(sa_chunk).for_each(|start| {
            let end = (start + sa_chunk).min(n);
            let ptr = isa_addr as *mut u32;
            for (rank, &pos) in sa.iter().enumerate().take(end).skip(start) {
                unsafe {
                    *ptr.add(pos as usize) = rank as u32;
                }
            }
        });

        let bwt: Vec<u8> = (0..n)
            .into_par_iter()
            .map(|i| {
                let p = sa[i] as usize;
                if p == 0 {
                    0x01
                } else {
                    text[p - 1]
                }
            })
            .collect();

        // Parallel Kasai LCP writing directly into disjoint `lcp[rank]` slots!
        let mut lcp = vec![0u32; n + 1];
        if n > 1 {
            let lcp_addr = lcp.as_mut_ptr() as usize;
            let chunk_size = n.div_ceil(num_threads).max(65_536);
            (0..n).into_par_iter().step_by(chunk_size).for_each(|start| {
                let end = (start + chunk_size).min(n);
                let lcp_ptr = lcp_addr as *mut u32;
                let mut h = 0usize;
                for pos in start..end {
                    let rank = isa[pos] as usize;
                    if rank == 0 {
                        h = 0;
                        continue;
                    }
                    let prev = sa[rank - 1] as usize;
                    let max_rem = (n - pos).min(n - prev);
                    if h < max_rem {
                        h += lcp_extend(&text[pos + h..n], &text[prev + h..n]);
                    } else {
                        h = max_rem;
                    }
                    unsafe {
                        *lcp_ptr.add(rank) = h as u32;
                    }
                    h = h.saturating_sub(1);
                }
            });
        }

        // Build k-mer SA bucket table (k=10 for >= 256kb -> 8 MiB, k=8 for smaller -> 512 KiB).
        // Uses LCP array to skip ~80% of random text[] reads when lcp[i] >= kmer_k.
        let kmer_k = if n >= 262_144 { 10 } else { 8 };
        let num_buckets = 1usize << (2 * kmer_k);
        let mut kmer_buckets = vec![(0u32, 0u32); num_buckets];

        let partial_runs: Vec<Vec<(usize, u32, u32)>> = (0..n)
            .into_par_iter()
            .step_by(sa_chunk)
            .map(|start| {
                let end = (start + sa_chunk).min(n);
                let mut runs: Vec<(usize, u32, u32)> = Vec::new();
                let mut cur_code: usize = usize::MAX;
                let mut cur_lo: u32 = 0;
                for (i, &sa_pos) in sa.iter().enumerate().take(end).skip(start) {
                    if cur_code != usize::MAX && (lcp[i] as usize) >= kmer_k {
                        continue;
                    }
                    let p = sa_pos as usize;
                    let code = if p + kmer_k <= n {
                        encode_kmer(&text[p..p + kmer_k], kmer_k)
                    } else {
                        None
                    };
                    match code {
                        Some(c) => {
                            if c != cur_code {
                                if cur_code != usize::MAX {
                                    runs.push((cur_code, cur_lo, i as u32));
                                }
                                cur_code = c;
                                cur_lo = i as u32;
                            }
                        }
                        None => {
                            if cur_code != usize::MAX {
                                runs.push((cur_code, cur_lo, i as u32));
                                cur_code = usize::MAX;
                            }
                        }
                    }
                }
                if cur_code != usize::MAX {
                    runs.push((cur_code, cur_lo, end as u32));
                }
                runs
            })
            .collect();

        for runs in partial_runs {
            for (code, lo, hi) in runs {
                let slot = &mut kmer_buckets[code];
                if slot.1 == 0 {
                    *slot = (lo, hi);
                } else {
                    slot.0 = slot.0.min(lo);
                    slot.1 = slot.1.max(hi);
                }
            }
        }

        // Build 4 MiB 16-mer Bloom filter for refs >= 64 kb using test-and-set to avoid
        // redundant cross-core cache-line exclusive ownership traffic.
        let has_bloom16 = n >= 65_536;
        let bloom16 = if has_bloom16 {
            use std::sync::atomic::{AtomicU64, Ordering};
            let atomic_bits: Vec<AtomicU64> = (0..BLOOM16_WORDS)
                .map(|_| AtomicU64::new(0))
                .collect();
            let b_chunk = n.div_ceil(num_threads).max(65_536);
            (0..n).into_par_iter().step_by(b_chunk).for_each(|start| {
                // Overlap by 15 bases at end of chunk so no 16-mer crossing a chunk boundary is missed
                let end = (start + b_chunk + 15).min(n);
                let mut w: u32 = 0;
                let mut run: usize = 0;
                for &b in &text[start..end] {
                    let c = ACGT_LUT[b as usize];
                    if c < 4 {
                        w = (w << 2) | (c as u32);
                        run += 1;
                        if run >= 16 {
                            let (h1, h2) = bloom16_hashes(w);
                            let idx1 = h1 >> 6;
                            let m1 = 1u64 << (h1 & 63);
                            if (atomic_bits[idx1].load(Ordering::Relaxed) & m1) == 0 {
                                atomic_bits[idx1].fetch_or(m1, Ordering::Relaxed);
                            }
                            let idx2 = h2 >> 6;
                            let m2 = 1u64 << (h2 & 63);
                            if (atomic_bits[idx2].load(Ordering::Relaxed) & m2) == 0 {
                                atomic_bits[idx2].fetch_or(m2, Ordering::Relaxed);
                            }
                        }
                    } else {
                        run = 0;
                    }
                }
            });
            atomic_bits.into_iter().map(|a| a.into_inner()).collect()
        } else {
            Vec::new()
        };

        Self {
            text,
            sa,
            isa,
            lcp,
            bwt,
            kmer_k,
            kmer_buckets,
            bloom16,
            has_bloom16,
        }
    }

    #[inline(always)]
    pub fn bloom16_may_contain(&self, kmer16: u32) -> bool {
        let (h1, h2) = bloom16_hashes(kmer16);
        let b1 = (unsafe { *self.bloom16.get_unchecked(h1 >> 6) } >> (h1 & 63)) & 1;
        if b1 == 0 {
            return false;
        }
        let b2 = (unsafe { *self.bloom16.get_unchecked(h2 >> 6) } >> (h2 & 63)) & 1;
        b2 != 0
    }

    /// Find the SA index with maximum LCP against `pat`, returning `(best_sa_idx, best_lcp)`.
    #[inline]
    pub fn find_longest_match(&self, pat: &[u8]) -> (usize, usize) {
        let n = self.sa.len();
        if pat.is_empty() || n <= 1 {
            return (0, 0);
        }

        let (mut lo, mut hi, mut l_lcp, mut r_lcp) = if let Some(code) = encode_kmer(pat, self.kmer_k) {
            let (blo, bhi) = self.kmer_buckets[code];
            if blo < bhi {
                (blo as usize, bhi as usize, self.kmer_k, self.kmer_k)
            } else {
                return (0, 0);
            }
        } else {
            (0usize, n, 0usize, 0usize)
        };

        if hi - lo <= 8 {
            let mut best_idx = lo;
            let mut best_l = 0usize;
            let min_known = l_lcp.min(r_lcp);
            for i in lo..hi {
                let p = self.sa[i] as usize;
                let l = min_known + lcp_extend(&self.text[p + min_known..], &pat[min_known..]);
                if l > best_l {
                    best_l = l;
                    best_idx = i;
                }
            }
            return (best_idx, best_l);
        }

        let mut best_idx = lo;
        let mut best_l = 0usize;
        let orig_lo = lo;
        let orig_hi = hi;

        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let p = self.sa[mid] as usize;
            let skip = l_lcp.min(r_lcp);
            let l = skip + lcp_extend(&self.text[p + skip..], &pat[skip..]);
            if l > best_l {
                best_l = l;
                best_idx = mid;
            }
            if l == pat.len() {
                return (mid, l);
            }
            let tb = self.text[p + l];
            let pb = pat[l];
            if tb < pb {
                lo = mid + 1;
                l_lcp = l;
            } else {
                hi = mid;
                r_lcp = l;
            }
        }

        if lo < orig_hi {
            let p = self.sa[lo] as usize;
            let l = lcp_extend(&self.text[p..], pat);
            if l > best_l {
                best_l = l;
                best_idx = lo;
            }
        }
        if lo > orig_lo {
            let p = self.sa[lo - 1] as usize;
            let l = lcp_extend(&self.text[p..], pat);
            if l > best_l {
                best_l = l;
                best_idx = lo - 1;
            }
        }
        (best_idx, best_l)
    }
}

/// Linear-time SA-IS fallback for small inputs or extreme tandem repeats.
pub fn sais_u8(text: &[u8]) -> Vec<u32> {
    let n = text.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    let mut sa = vec![-1i32; n];
    sais_u8_rec(text, &mut sa, 256);
    sa.into_iter().map(|x| x as u32).collect()
}

#[inline(always)]
fn get_bit(bits: &[u64], i: usize) -> bool {
    (bits[i >> 6] >> (i & 63)) & 1 != 0
}

#[inline(always)]
fn set_bit(bits: &mut [u64], i: usize) {
    bits[i >> 6] |= 1u64 << (i & 63);
}

#[inline(always)]
fn is_lms(t: &[u64], i: usize) -> bool {
    i > 0 && get_bit(t, i) && !get_bit(t, i - 1)
}

fn sais_u8_rec(s: &[u8], sa: &mut [i32], k: usize) {
    let n = s.len();
    let mut t = vec![0u64; (n + 63) >> 6];
    set_bit(&mut t, n - 1);
    for i in (0..n - 1).rev() {
        let si = s[i];
        let si1 = s[i + 1];
        if si < si1 || (si == si1 && get_bit(&t, i + 1)) {
            set_bit(&mut t, i);
        }
    }

    let mut bkt_cnt = vec![0usize; k];
    for &c in s {
        bkt_cnt[c as usize] += 1;
    }

    let mut bkt = vec![0usize; k];
    let get_bkt_ends = |bkt: &mut [usize]| {
        let mut sum = 0usize;
        for i in 0..k {
            sum += bkt_cnt[i];
            bkt[i] = sum;
        }
    };

    sa.fill(-1);
    get_bkt_ends(&mut bkt);
    for (i, &c_val) in s.iter().enumerate().take(n).skip(1) {
        if is_lms(&t, i) {
            let c = c_val as usize;
            bkt[c] -= 1;
            sa[bkt[c]] = i as i32;
        }
    }

    induce_u8(s, sa, &t, &mut bkt, &bkt_cnt);

    let mut n1 = 0usize;
    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms(&t, p) {
            sa[n1] = p as i32;
            n1 += 1;
        }
    }

    sa[n1..].fill(-1);
    let mut name = 0i32;
    let mut prev: i32 = -1;
    for i in 0..n1 {
        let pos = sa[i] as usize;
        let mut diff = false;
        if prev < 0 {
            diff = true;
        } else {
            let p_prev = prev as usize;
            for d in 0..n {
                if s[pos + d] != s[p_prev + d] || get_bit(&t, pos + d) != get_bit(&t, p_prev + d) {
                    diff = true;
                    break;
                } else if d > 0 && (is_lms(&t, pos + d) || is_lms(&t, p_prev + d)) {
                    break;
                }
            }
        }
        if diff {
            name += 1;
            prev = pos as i32;
        }
        let slot = n1 + (pos >> 1);
        sa[slot] = name - 1;
    }

    let mut j = n - 1;
    for i in (n1..n).rev() {
        if sa[i] >= 0 {
            sa[j] = sa[i];
            if j == 0 {
                break;
            }
            j -= 1;
        }
    }

    let s1_start = n - n1;
    if (name as usize) < n1 {
        let s1: Vec<i32> = sa[s1_start..n].to_vec();
        let mut sa1 = vec![-1i32; n1];
        sais_i32_rec(&s1, &mut sa1, name as usize);
        sa[..n1].copy_from_slice(&sa1);
    } else {
        for i in 0..n1 {
            let v = sa[s1_start + i] as usize;
            sa[v] = i as i32;
        }
    }

    let mut j = 0usize;
    for i in 1..n {
        if is_lms(&t, i) {
            sa[s1_start + j] = i as i32;
            j += 1;
        }
    }
    for i in 0..n1 {
        let idx = sa[i] as usize;
        sa[i] = sa[s1_start + idx];
    }
    sa[n1..].fill(-1);

    get_bkt_ends(&mut bkt);
    for i in (0..n1).rev() {
        let pos = sa[i] as usize;
        sa[i] = -1;
        let c = s[pos] as usize;
        bkt[c] -= 1;
        sa[bkt[c]] = pos as i32;
    }

    induce_u8(s, sa, &t, &mut bkt, &bkt_cnt);
}

fn induce_u8(s: &[u8], sa: &mut [i32], t: &[u64], bkt: &mut [usize], bkt_cnt: &[usize]) {
    let n = s.len();
    let k = bkt_cnt.len();
    let mut sum = 0usize;
    for i in 0..k {
        bkt[i] = sum;
        sum += bkt_cnt[i];
    }
    for i in 0..n {
        let j = sa[i] - 1;
        if j >= 0 && !get_bit(t, j as usize) {
            let c = s[j as usize] as usize;
            sa[bkt[c]] = j;
            bkt[c] += 1;
        }
    }
    sum = 0;
    for i in 0..k {
        sum += bkt_cnt[i];
        bkt[i] = sum;
    }
    for i in (0..n).rev() {
        let j = sa[i] - 1;
        if j >= 0 && get_bit(t, j as usize) {
            let c = s[j as usize] as usize;
            bkt[c] -= 1;
            sa[bkt[c]] = j;
        }
    }
}

fn sais_i32_rec(s: &[i32], sa: &mut [i32], k: usize) {
    let n = s.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        sa[0] = 0;
        return;
    }
    let mut t = vec![0u64; (n + 63) >> 6];
    set_bit(&mut t, n - 1);
    for i in (0..n - 1).rev() {
        let si = s[i];
        let si1 = s[i + 1];
        if si < si1 || (si == si1 && get_bit(&t, i + 1)) {
            set_bit(&mut t, i);
        }
    }

    let mut bkt_cnt = vec![0usize; k];
    for &c in s {
        bkt_cnt[c as usize] += 1;
    }
    let mut bkt = vec![0usize; k];
    let set_ends = |bkt: &mut [usize]| {
        let mut sum = 0usize;
        for i in 0..k {
            sum += bkt_cnt[i];
            bkt[i] = sum;
        }
    };

    sa.fill(-1);
    set_ends(&mut bkt);
    for (i, &c_val) in s.iter().enumerate().take(n).skip(1) {
        if is_lms(&t, i) {
            let c = c_val as usize;
            bkt[c] -= 1;
            sa[bkt[c]] = i as i32;
        }
    }

    induce_i32(s, sa, &t, &mut bkt, &bkt_cnt);

    let mut n1 = 0usize;
    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms(&t, p) {
            sa[n1] = p as i32;
            n1 += 1;
        }
    }

    sa[n1..].fill(-1);
    let mut name = 0i32;
    let mut prev: i32 = -1;
    for i in 0..n1 {
        let pos = sa[i] as usize;
        let mut diff = false;
        if prev < 0 {
            diff = true;
        } else {
            let p_prev = prev as usize;
            for d in 0..n {
                if s[pos + d] != s[p_prev + d] || get_bit(&t, pos + d) != get_bit(&t, p_prev + d) {
                    diff = true;
                    break;
                } else if d > 0 && (is_lms(&t, pos + d) || is_lms(&t, p_prev + d)) {
                    break;
                }
            }
        }
        if diff {
            name += 1;
            prev = pos as i32;
        }
        let slot = n1 + (pos >> 1);
        sa[slot] = name - 1;
    }

    let mut j = n - 1;
    for i in (n1..n).rev() {
        if sa[i] >= 0 {
            sa[j] = sa[i];
            if j == 0 {
                break;
            }
            j -= 1;
        }
    }

    let s1_start = n - n1;
    if (name as usize) < n1 {
        let s1: Vec<i32> = sa[s1_start..n].to_vec();
        let mut sa1 = vec![-1i32; n1];
        sais_i32_rec(&s1, &mut sa1, name as usize);
        sa[..n1].copy_from_slice(&sa1);
    } else {
        for i in 0..n1 {
            let v = sa[s1_start + i] as usize;
            sa[v] = i as i32;
        }
    }

    let mut j = 0usize;
    for i in 1..n {
        if is_lms(&t, i) {
            sa[s1_start + j] = i as i32;
            j += 1;
        }
    }
    for i in 0..n1 {
        let idx = sa[i] as usize;
        sa[i] = sa[s1_start + idx];
    }
    sa[n1..].fill(-1);

    set_ends(&mut bkt);
    for i in (0..n1).rev() {
        let pos = sa[i] as usize;
        sa[i] = -1;
        let c = s[pos] as usize;
        bkt[c] -= 1;
        sa[bkt[c]] = pos as i32;
    }

    induce_i32(s, sa, &t, &mut bkt, &bkt_cnt);
}

fn induce_i32(s: &[i32], sa: &mut [i32], t: &[u64], bkt: &mut [usize], bkt_cnt: &[usize]) {
    let n = s.len();
    let k = bkt_cnt.len();
    let mut sum = 0usize;
    for i in 0..k {
        bkt[i] = sum;
        sum += bkt_cnt[i];
    }
    for i in 0..n {
        let j = sa[i] - 1;
        if j >= 0 && !get_bit(t, j as usize) {
            let c = s[j as usize] as usize;
            sa[bkt[c]] = j;
            bkt[c] += 1;
        }
    }
    sum = 0;
    for i in 0..k {
        sum += bkt_cnt[i];
        bkt[i] = sum;
    }
    for i in (0..n).rev() {
        let j = sa[i] - 1;
        if j >= 0 && get_bit(t, j as usize) {
            let c = s[j as usize] as usize;
            bkt[c] -= 1;
            sa[bkt[c]] = j;
        }
    }
}
