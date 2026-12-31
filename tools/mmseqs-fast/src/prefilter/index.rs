//! Target k-mer index (`IndexBuilder::fillDatabase` + `IndexTable` + `SequenceLookup`).
//!
//! Single-pass 256-MSD-bucketed L2-resident counting sort: extracts unique k-mers per target
//! ONCE in contiguous per-thread sequence ranges, then counts & scatters each MSD bucket in
//! thread order -> entries are strictly sorted by ascending `seq` with ZERO atomics and ZERO
//! per-kmer sorting.

use super::kmer::{kmer_index, pow20};
use super::tantan;
use crate::matrix::{ALPH, X};
use crate::seqdb::SeqDb;
use crate::util::{par_for, SendPtr};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Default)]
#[repr(C, packed)]
pub struct Entry {
    pub seq: u32,
    pub pos: u16,
}

pub struct KmerTable {
    /// `offsets[k]..offsets[k+1]` indexes `entries` for k-mer k.
    pub offsets: Vec<u32>,
    /// Optional L3-resident 1-bit-per-kmer occupancy bitset (8 MB for k=6).
    pub nonempty: Vec<u64>,
    pub entries: Vec<Entry>,
    pub masked_residues: usize,
}

/// Masked target sequences (`SequenceLookup`).
pub struct Lookup {
    pub data: Vec<u8>,
    pub off: Vec<usize>,
}

impl Lookup {
    #[inline]
    pub fn get(&self, i: usize) -> &[u8] {
        &self.data[self.off[i]..self.off[i + 1]]
    }

    /// Build a sub-lookup by gathering keys `keys` from an already-masked `Lookup`.
    #[allow(clippy::uninit_vec)]
    pub fn gather(&self, keys: &[u32], threads: usize) -> Lookup {
        let m = keys.len();
        let mut off = Vec::with_capacity(m + 1);
        off.push(0usize);
        let mut tot = 0usize;
        for &k in keys {
            let k = k as usize;
            tot += self.off[k + 1] - self.off[k];
            off.push(tot);
        }
        let mut data: Vec<u8> = Vec::with_capacity(tot);
        // SAFETY: every byte in 0..tot is initialized below.
        unsafe { data.set_len(tot) };
        let dp = SendPtr(data.as_mut_ptr());
        let off_ref = &off;
        par_for(m, threads, 512, |_, i| {
            let k = keys[i] as usize;
            let s0 = self.off[k];
            let l = self.off[k + 1] - s0;
            let dp = &dp;
            unsafe {
                std::ptr::copy_nonoverlapping(self.data.as_ptr().add(s0), dp.0.add(off_ref[i]), l);
            }
        });
        Lookup { data, off }
    }
}

pub struct MaskOpts<'a> {
    pub tantan: bool,
    pub lower_case: bool,
    pub min_prob: f64,
    pub lr: &'a [[f64; ALPH]; ALPH],
}

/// Masks a copy of every target; returns the lookup and the number of masked residues.
#[allow(clippy::uninit_vec)]
pub fn build_lookup(t: &SeqDb, m: &MaskOpts, threads: usize) -> (Lookup, usize) {
    let n = t.n();
    let mut off = Vec::with_capacity(n + 1);
    off.push(0usize);
    for i in 0..n {
        off.push(off[i] + t.len[i] as usize);
    }
    let tot = off[n];
    let mut data: Vec<u8> = Vec::with_capacity(tot);
    // SAFETY: every byte in 0..tot is copied from `t.seq(i)` below.
    unsafe { data.set_len(tot) };
    let dp = SendPtr(data.as_mut_ptr());
    let masked = AtomicUsize::new(0);
    let threads = threads.max(1).min(n.max(1));
    let next = AtomicUsize::new(0);
    let off_ref = &off;
    std::thread::scope(|s| {
        for _ in 0..threads {
            let dp = &dp;
            let masked = &masked;
            let next = &next;
            s.spawn(move || {
                let mut buf = Vec::new();
                let mut scale = Vec::new();
                let mut local_masked = 0usize;
                loop {
                    let start = next.fetch_add(64, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + 64).min(n);
                    for i in start..end {
                        // SAFETY: target ranges are disjoint.
                        let dst = unsafe { std::slice::from_raw_parts_mut(dp.0.add(off_ref[i]), off_ref[i + 1] - off_ref[i]) };
                        dst.copy_from_slice(t.seq(i));
                        if m.tantan {
                            local_masked += tantan::mask_ws(dst, m.lr, m.min_prob, &mut buf, &mut scale);
                        }
                        if m.lower_case {
                            for (c, &r) in dst.iter_mut().zip(t.raw_seq(i)) {
                                if r.is_ascii_lowercase() {
                                    *c = X;
                                    local_masked += 1;
                                }
                            }
                        }
                    }
                }
                masked.fetch_add(local_masked, Ordering::Relaxed);
            });
        }
    });
    (Lookup { data, off }, masked.into_inner())
}

#[cfg(feature = "fixed-seeds")]
#[path = "fixed_seeds.rs"]
mod fixed_seeds;

/// Extract unique `(kmer << 16 | first_pos)` for one (masked) target, sorted by k-mer.
#[inline]
fn target_kmers_packed(seq: &[u8], pat: &[usize], span: usize, thr: i32, id_score: &[i8; ALPH], out: &mut Vec<u64>) {
    #[cfg(feature = "fixed-seeds")]
    let handled = fixed_seeds::extract(seq, pat, span, thr, id_score, out);
    #[cfg(not(feature = "fixed-seeds"))]
    let handled = false;
    if !handled {
        extract_target_seeds(seq, pat, span, thr, id_score, out);
    }
    out.sort_unstable();
    out.dedup_by_key(|x| *x >> 16);
}

#[inline]
fn extract_target_seeds(seq: &[u8], pat: &[usize], span: usize, thr: i32, id_score: &[i8; ALPH], out: &mut Vec<u64>) {
    out.clear();
    let slen = seq.len();
    if slen < span {
        return;
    }
    let last = slen - span;
    if pat.len() == 6 {
        let (p0, p1, p2, p3, p4, p5) = (pat[0], pat[1], pat[2], pat[3], pat[4], pat[5]);
        for start in 0..=last {
            // SAFETY: start + p_i < start + span <= slen.
            unsafe {
                let c0 = *seq.get_unchecked(start + p0);
                let c1 = *seq.get_unchecked(start + p1);
                let c2 = *seq.get_unchecked(start + p2);
                let c3 = *seq.get_unchecked(start + p3);
                let c4 = *seq.get_unchecked(start + p4);
                let c5 = *seq.get_unchecked(start + p5);
                if c0 == X || c1 == X || c2 == X || c3 == X || c4 == X || c5 == X {
                    continue;
                }
                if thr > 0 {
                    let sc = *id_score.get_unchecked(c0 as usize) as i32
                        + *id_score.get_unchecked(c1 as usize) as i32
                        + *id_score.get_unchecked(c2 as usize) as i32
                        + *id_score.get_unchecked(c3 as usize) as i32
                        + *id_score.get_unchecked(c4 as usize) as i32
                        + *id_score.get_unchecked(c5 as usize) as i32;
                    if sc < thr {
                        continue;
                    }
                }
                let km = (c0 as u64)
                    + 20 * ((c1 as u64)
                        + 20 * ((c2 as u64)
                            + 20 * ((c3 as u64) + 20 * ((c4 as u64) + 20 * (c5 as u64)))));
                out.push((km << 16) | (start as u16 as u64));
            }
        }
    } else {
        let mut kmer = [0u8; 8];
        for start in 0..=last {
            let mut has_x = false;
            let mut score = 0i32;
            for (d, &p) in pat.iter().enumerate() {
                let c = seq[start + p];
                has_x |= c == X;
                kmer[d] = c;
                score += id_score[c as usize] as i32;
            }
            if has_x || (thr > 0 && score < thr) {
                continue;
            }
            let km = kmer_index(&kmer[..pat.len()]) as u64;
            out.push((km << 16) | (start as u16 as u64));
        }
    }
}

/// Compact 8-byte record when `n < (1 << 30)` and `bshift <= 18`:
/// `(seq << 34) | (pos << 18) | km_lo`.
#[inline]
fn pack_rec(seq: u32, pos: u16, km_lo: u32) -> u64 {
    ((seq as u64) << 34) | ((pos as u64) << 18) | (km_lo as u64)
}

#[allow(clippy::too_many_arguments, clippy::uninit_vec)]
pub fn build_table(lookup: &Lookup, n: usize, k: usize, pat: &[usize], span: usize, thr: i32, diag: &[i8; ALPH], threads: usize) -> KmerTable {
    let tsize = pow20(k);
    let threads = threads.max(1).min(n.max(1));

    // Choose MSD shift so bucket count <= 256 and `bshift <= 18` for k <= 6 (L2/L3-resident counts).
    // For k=5 (3.2M): bshift=14 -> 196 buckets of 16,384 (64 KB counts).
    // For k=6 (64M):  bshift=18 -> 245 buckets of 262,144 (1 MB counts).
    // For k=7 (1.28B): bshift=23 -> 153 buckets of 8.39M (fallback path).
    if k <= 6 && n < (1 << 30) {
        let bshift: u32 = if k == 5 { 14 } else { 18 };
        let bmask: u32 = (1u32 << bshift) - 1;
        let blen: usize = 1usize << bshift;
        let nb: usize = tsize.div_ceil(blen);

        // Phase 1: Parallel single-pass extraction over contiguous sequence ranges per thread!
        // Because thread `t` processes `lo..hi` in ascending `seq` order, each thread's bucket
        // vectors are ALREADY sorted by ascending `seq`.
        let per = n.div_ceil(threads);
        let mut t_buckets: Vec<Vec<Vec<u64>>> = (0..threads)
            .map(|_| (0..nb).map(|_| Vec::new()).collect())
            .collect();

        std::thread::scope(|s| {
            for (t, buckets) in t_buckets.iter_mut().enumerate() {
                let lo = (t * per).min(n);
                let hi = ((t + 1) * per).min(n);
                s.spawn(move || {
                    let mut tmp: Vec<u64> = Vec::with_capacity(1024);
                    for seq in lo..hi {
                        target_kmers_packed(lookup.get(seq), pat, span, thr, diag, &mut tmp);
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

        // Compute prefix sums of bucket totals -> exact entry slice [b_off[b]..b_off[b+1]] per bucket.
        let mut b_off = vec![0usize; nb + 1];
        let mut total = 0usize;
        for (b, bo) in b_off.iter_mut().enumerate().take(nb) {
            *bo = total;
            for tb in &t_buckets {
                total += tb[b].len();
            }
        }
        b_off[nb] = total;
        assert!(total < u32::MAX as usize, "prefilter index exceeds 2^32 entries; target splitting is not supported");

        let mut offsets: Vec<u32> = Vec::with_capacity(tsize + 1);
        // SAFETY: every offset 0..=tsize is written once below.
        unsafe { offsets.set_len(tsize + 1) };
        offsets[tsize] = total as u32;

        let mut nonempty: Vec<u64> = if k == 6 { vec![0u64; tsize.div_ceil(64)] } else { Vec::new() };

        let mut entries: Vec<Entry> = Vec::with_capacity(total);
        // SAFETY: every entry 0..total is written once below.
        unsafe { entries.set_len(total) };

        let op = SendPtr(offsets.as_mut_ptr());
        let ep = SendPtr(entries.as_mut_ptr());
        let np = SendPtr(nonempty.as_mut_ptr());
        let tb_ref = &t_buckets;
        let bo_ref = &b_off;

        // Phase 2: Parallel per-bucket L2-resident counting sort in thread order 0..threads.
        // ZERO atomics, ZERO Phase-3 sort!
        let next_b = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                let op = &op;
                let ep = &ep;
                let np = &np;
                let next_b = &next_b;
                s.spawn(move || {
                    let mut cnt = vec![0u32; blen];
                    loop {
                        let b = next_b.fetch_add(1, Ordering::Relaxed);
                        if b >= nb {
                            break;
                        }
                        let km_base = b * blen;
                        let km_cnt = (tsize - km_base).min(blen);
                        let base_entry = bo_ref[b] as u32;
                        let end_entry = bo_ref[b + 1] as u32;
                        if base_entry == end_entry {
                            // Empty bucket: fill offsets directly.
                            let dst = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                            dst.fill(base_entry);
                            continue;
                        }
                        cnt[..km_cnt].fill(0);
                        for tb in tb_ref {
                            for &r in &tb[b] {
                                cnt[(r & bmask as u64) as usize] += 1;
                            }
                        }
                        let mut sum = base_entry;
                        let off_slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                        let set_ne = k == 6;
                        for (i, c_ref) in cnt[..km_cnt].iter_mut().enumerate() {
                            let c = *c_ref;
                            off_slice[i] = sum;
                            *c_ref = sum;
                            sum += c;
                            if set_ne && c != 0 {
                                let km = km_base + i;
                                // Note: km_base is a multiple of 2^18 (multiple of 64), so buckets never share a u64 word!
                                unsafe { *np.0.add(km >> 6) |= 1u64 << (km & 63) };
                            }
                        }
                        for tb in tb_ref {
                            for &r in &tb[b] {
                                let lo = (r & bmask as u64) as usize;
                                let slot = cnt[lo] as usize;
                                cnt[lo] = (slot + 1) as u32;
                                let seq = (r >> 34) as u32;
                                let pos = ((r >> 18) & 0xFFFF) as u16;
                                // SAFETY: disjoint slots across buckets and within bucket by prefix sum.
                                unsafe { *ep.0.add(slot) = Entry { seq, pos } };
                            }
                        }
                    }
                });
            }
        });
        drop(t_buckets);
        return KmerTable { offsets, nonempty, entries, masked_residues: 0 };
    }

    // Fallback for k == 7 or n >= 2^30 (rare): single-pass flat collection + atomic scatter.
    let counts: Vec<std::sync::atomic::AtomicU32> = (0..tsize + 1).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
    let per = n.div_ceil(threads);
    let mut t_vecs: Vec<Vec<(u32, u32, u16)>> = (0..threads).map(|_| Vec::new()).collect();
    std::thread::scope(|s| {
        for (t, tv) in t_vecs.iter_mut().enumerate() {
            let lo = (t * per).min(n);
            let hi = ((t + 1) * per).min(n);
            let counts = &counts;
            s.spawn(move || {
                let mut tmp: Vec<u64> = Vec::with_capacity(1024);
                for seq in lo..hi {
                    target_kmers_packed(lookup.get(seq), pat, span, thr, diag, &mut tmp);
                    let seq32 = seq as u32;
                    for &kv in &tmp {
                        let km = (kv >> 16) as u32;
                        let pos = kv as u16;
                        counts[km as usize].fetch_add(1, Ordering::Relaxed);
                        tv.push((km, seq32, pos));
                    }
                }
            });
        }
    });
    let mut total: u64 = 0;
    for c in counts.iter() {
        let v = c.load(Ordering::Relaxed) as u64;
        c.store(total.try_into().expect("prefilter index exceeds 2^32 entries"), Ordering::Relaxed);
        total += v;
    }
    let total: usize = total.try_into().unwrap();
    let mut entries = vec![Entry::default(); total];
    let ep = SendPtr(entries.as_mut_ptr());
    std::thread::scope(|s| {
        for tv in &t_vecs {
            let ep = &ep;
            let counts = &counts;
            s.spawn(move || {
                for &(km, seq, pos) in tv {
                    let slot = counts[km as usize].fetch_add(1, Ordering::Relaxed) as usize;
                    unsafe { *ep.0.add(slot) = Entry { seq, pos } };
                }
            });
        }
    });
    let mut offsets: Vec<u32> = Vec::with_capacity(tsize + 1);
    offsets.push(0);
    for c in counts.iter().take(tsize) {
        offsets.push(c.load(Ordering::Relaxed));
    }
    drop(counts);
    drop(t_vecs);
    let chunk = 1 << 14;
    let nchunks = tsize.div_ceil(chunk);
    let ep = SendPtr(entries.as_mut_ptr());
    par_for(nchunks, threads, 1, |_, c| {
        let ep = &ep;
        for km in c * chunk..((c + 1) * chunk).min(tsize) {
            let (a, b) = (offsets[km] as usize, offsets[km + 1] as usize);
            if b - a > 1 {
                let list = unsafe { std::slice::from_raw_parts_mut(ep.0.add(a), b - a) };
                list.sort_unstable_by_key(|e| e.seq);
            }
        }
    });
    KmerTable { offsets, nonempty: Vec::new(), entries, masked_residues: 0 }
}

impl KmerTable {
    #[inline]
    pub fn list(&self, km: usize) -> &[Entry] {
        &self.entries[self.offsets[km] as usize..self.offsets[km + 1] as usize]
    }
}

#[cfg(all(test, feature = "fixed-seeds"))]
#[test]
fn fixed_seeds_match_rust_before_sorting() {
    use super::kmer::pattern;
    let mut state = 17u32;
    let data: Vec<u8> = (0..66000).map(|_| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 16) % 21) as u8
    }).collect();
    let diag = std::array::from_fn(|i| (i as i8) * 5 - 32);
    let (mut reference, mut actual) = (Vec::new(), Vec::new());
    for k in 5..=7 {
        for spaced in [false, true] {
            let (pat, span) = pattern(k, spaced);
            for len in [0, span - 1, span, span + 1, 512, data.len()] {
                for thr in [-1, 0, 1, 112, i32::MAX] {
                    let seq = &data[..len];
                    extract_target_seeds(seq, &pat, span, thr, &diag, &mut reference);
                    assert!(fixed_seeds::extract(seq, &pat, span, thr, &diag, &mut actual));
                    assert_eq!(actual, reference);
                }
            }
        }
    }
    assert!(!fixed_seeds::extract(&data, &[0, 2, 3, 4, 5], 6, 0, &diag, &mut actual));
}
