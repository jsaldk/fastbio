//! Target k-mer index (`IndexBuilder::fillDatabase` + `IndexTable` + `SequenceLookup`).
//!
//! For every k-mer: the list of (target id, first position of that k-mer in the target),
//! sorted by target id. Targets are tantan-masked first; the masked sequences are kept
//! for ungapped diagonal scoring.

use super::kmer::{kmer_index, pow20};
use super::tantan;
use crate::matrix::{ALPH, X};
use crate::seqdb::SeqDb;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, Default)]
#[repr(C, packed)]
pub struct Entry {
    pub seq: u32,
    pub pos: u16,
}

pub struct KmerTable {
    /// `offsets[k]..offsets[k+1]` indexes `entries` for k-mer k.
    pub offsets: Vec<u32>,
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
}

pub struct MaskOpts<'a> {
    pub tantan: bool,
    pub lower_case: bool,
    pub min_prob: f64,
    pub lr: &'a [[f64; ALPH]; ALPH],
}

/// Masks a copy of every target; returns the lookup and the number of masked residues.
pub fn build_lookup(t: &SeqDb, m: &MaskOpts, threads: usize) -> (Lookup, usize) {
    let n = t.n();
    let mut off = Vec::with_capacity(n + 1);
    off.push(0usize);
    for i in 0..n {
        off.push(off[i] + t.len[i] as usize);
    }
    let mut data = vec![0u8; off[n]];
    let dp = crate::util::SendPtr(data.as_mut_ptr());
    let masked = std::sync::atomic::AtomicUsize::new(0);
    let bufs: Vec<std::sync::Mutex<Vec<f32>>> = (0..threads.max(1)).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    crate::util::par_for(n, threads, 64, |th, i| {
        let dp = &dp;
        // SAFETY: target ranges are disjoint.
        let dst = unsafe { std::slice::from_raw_parts_mut(dp.0.add(off[i]), off[i + 1] - off[i]) };
        dst.copy_from_slice(t.seq(i));
        let mut cnt = 0;
        if m.tantan {
            let mut buf = bufs[th].lock().unwrap();
            cnt += tantan::mask(dst, m.lr, m.min_prob, &mut buf);
        }
        if m.lower_case {
            for (c, &r) in dst.iter_mut().zip(t.raw_seq(i)) {
                if r.is_ascii_lowercase() {
                    *c = X;
                    cnt += 1;
                }
            }
        }
        masked.fetch_add(cnt, Ordering::Relaxed);
    });
    (Lookup { data, off }, masked.into_inner())
}

/// Unique k-mers of one (masked) target: (k-mer index, first position), sorted by k-mer.
fn target_kmers(seq: &[u8], pat: &[usize], span: usize, thr: i32, id_score: &[i8; ALPH], out: &mut Vec<(u32, u16)>) {
    out.clear();
    if seq.len() < span {
        return;
    }
    let mut kmer = [0u8; 8];
    for start in 0..=seq.len() - span {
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
        out.push((kmer_index(&kmer[..pat.len()]) as u32, start as u16));
    }
    out.sort_unstable();
    out.dedup_by_key(|e| e.0);
}

pub fn build_table(lookup: &Lookup, n: usize, k: usize, pat: &[usize], span: usize, thr: i32, diag: &[i8; ALPH], threads: usize) -> KmerTable {
    let tsize = pow20(k);
    let counts: Vec<AtomicU32> = (0..tsize + 1).map(|_| AtomicU32::new(0)).collect();
    let bufs: Vec<std::sync::Mutex<Vec<(u32, u16)>>> = (0..threads.max(1)).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    crate::util::par_for(n, threads, 64, |th, i| {
        let mut b = bufs[th].lock().unwrap();
        target_kmers(lookup.get(i), pat, span, thr, diag, &mut b);
        for &(km, _) in b.iter() {
            counts[km as usize].fetch_add(1, Ordering::Relaxed);
        }
    });
    let mut total: u64 = 0;
    for c in counts.iter() {
        let v = c.load(Ordering::Relaxed) as u64;
        c.store(total.try_into().expect("prefilter index exceeds 2^32 entries; target splitting is not supported"), Ordering::Relaxed);
        total += v;
    }
    let total: usize = total.try_into().unwrap();
    assert!(total < u32::MAX as usize, "prefilter index exceeds 2^32 entries; target splitting is not supported");
    let mut entries = vec![Entry::default(); total];
    let ep = crate::util::SendPtr(entries.as_mut_ptr());
    crate::util::par_for(n, threads, 64, |th, i| {
        let ep = &ep;
        let mut b = bufs[th].lock().unwrap();
        target_kmers(lookup.get(i), pat, span, thr, diag, &mut b);
        for &(km, pos) in b.iter() {
            let slot = counts[km as usize].fetch_add(1, Ordering::Relaxed) as usize;
            // SAFETY: each slot is handed out exactly once by the atomic cursor.
            unsafe { *ep.0.add(slot) = Entry { seq: i as u32, pos } };
        }
    });
    // cursors now hold list ends; shift to starts
    let mut offsets: Vec<u32> = Vec::with_capacity(tsize + 1);
    offsets.push(0);
    for c in counts.iter().take(tsize) {
        offsets.push(c.load(Ordering::Relaxed));
    }
    drop(counts);
    let chunk = 1 << 14;
    let nchunks = tsize.div_ceil(chunk);
    let ep = crate::util::SendPtr(entries.as_mut_ptr());
    crate::util::par_for(nchunks, threads, 1, |_, c| {
        let ep = &ep;
        for km in c * chunk..((c + 1) * chunk).min(tsize) {
            let (a, b) = (offsets[km] as usize, offsets[km + 1] as usize);
            if b - a > 1 {
                // SAFETY: k-mer lists are disjoint.
                let list = unsafe { std::slice::from_raw_parts_mut(ep.0.add(a), b - a) };
                list.sort_unstable_by_key(|e| e.seq);
            }
        }
    });
    KmerTable { offsets, entries, masked_residues: 0 }
}

impl KmerTable {
    #[inline]
    pub fn list(&self, km: usize) -> &[Entry] {
        &self.entries[self.offsets[km] as usize..self.offsets[km + 1] as usize]
    }
}
