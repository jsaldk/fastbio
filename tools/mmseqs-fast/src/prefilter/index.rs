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
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Barrier;

#[cfg(target_os = "linux")]
#[inline]
fn madvise_hugepage<T>(ptr: *mut T, len: usize) {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    let bytes = len * std::mem::size_of::<T>();
    if bytes >= (2 << 20) {
        let addr = (ptr as usize) & !4095usize;
        let adj_bytes = bytes + ((ptr as usize) - addr);
        unsafe {
            madvise(addr as *mut std::ffi::c_void, adj_bytes, MADV_HUGEPAGE);
        }
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
fn madvise_hugepage<T>(_ptr: *mut T, _len: usize) {}

#[inline(always)]
unsafe fn prefetch_l1<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = p;
    }
}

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
    let mut run_tot = 0usize;
    for &l in &t.len {
        run_tot += l as usize;
        off.push(run_tot);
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

/// Extract unique `(kmer << 16 | first_pos)` for one (masked) target, deduplicated by k-mer
/// using a small reusable open-addressing hash table (`seen_km`/`seen_gen`) instead of
/// `O(L log L)` sorting. Emits exact first occurrence per distinct k-mer in sequence order
/// (`build_table` assigns each target's entries to distinct k-mers so per-target k-mer order
/// does not affect any k-mer's posting list!).
#[inline]
#[allow(clippy::too_many_arguments)]
fn target_kmers_packed_dedup(
    seq: &[u8],
    pat: &[usize],
    span: usize,
    thr: i32,
    id_score: &[i8; ALPH],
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
    let last = slen - span;
    let n_pos = last + 1;
    // Open-addressing hash table sized to power-of-2 >= 2 * n_pos (min 512, load <= 0.5).
    let want_cap = (n_pos * 2).next_power_of_two().max(512);
    if seen_km.len() < want_cap {
        seen_km.resize(want_cap, 0);
        seen_gen.resize(want_cap, 0);
    }
    // Use exact power-of-2 table slice of size `want_cap` (L1-resident 3-6 KB for typical 350aa seqs).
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
            // SAFETY: start + p_i < start + span <= slen; alphabet codes are in 0..=X (20).
            unsafe {
                let c0 = *seq.get_unchecked(start + p0);
                let c1 = *seq.get_unchecked(start + p1);
                let c2 = *seq.get_unchecked(start + p2);
                let c3 = *seq.get_unchecked(start + p3);
                let c4 = *seq.get_unchecked(start + p4);
                let c5 = *seq.get_unchecked(start + p5);
                if c0.max(c1).max(c2).max(c3).max(c4).max(c5) == X {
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

/// Compact 8-byte record when `n < (1 << 30)` and `bshift <= 18`:
/// `(seq << 34) | (pos << 18) | km_lo`.
#[inline]
fn pack_rec(seq: u32, pos: u16, km_lo: u32) -> u64 {
    ((seq as u64) << 34) | ((pos as u64) << 18) | (km_lo as u64)
}

/// Fused target masking + bounded-memory 2-pass MSD table build using a single persistent
/// worker thread scope (`Barrier`-synchronized, zero per-batch thread spawn overhead, zero
/// DRAM re-read of `lookup.data` during Pass 1). Falls back to `build_lookup` + `build_table`
/// for small DBs or `k > 6`.
#[allow(clippy::too_many_arguments, clippy::uninit_vec)]
pub fn build_lookup_and_table(
    t: &SeqDb,
    m: &MaskOpts,
    k: usize,
    pat: &[usize],
    span: usize,
    thr: i32,
    diag: &[i8; ALPH],
    threads: usize,
) -> (Lookup, usize, KmerTable, f64) {
    let t0 = std::time::Instant::now();
    let n = t.n();
    let tot = t.total_residues();
    if !(k <= 6 && n < (1 << 30) && tot > 24_000_000) {
        let (lookup, masked) = build_lookup(t, m, threads);
        let t_mask = t0.elapsed().as_secs_f64();
        let table = build_table(&lookup, n, k, pat, span, thr, diag, threads);
        return (lookup, masked, table, t_mask);
    }

    let tsize = pow20(k);
    let threads = threads.max(1).min(n.max(1));
    // bshift = 16 -> 65,536 k-mers/bucket = 256 KiB per bucket (100% private L2-resident on Zen1)
    // and fits Pass-1 low keys in 2-byte `u16`.
    let bshift: u32 = if k == 5 { 14 } else { 16 };
    let bmask: u32 = (1u32 << bshift) - 1;
    let blen: usize = 1usize << bshift;
    let nb: usize = tsize.div_ceil(blen);

    let mut off = Vec::with_capacity(n + 1);
    off.push(0usize);
    let mut run_tot = 0usize;
    for &l in &t.len {
        run_tot += l as usize;
        off.push(run_tot);
    }
    let mut data: Vec<u8> = Vec::with_capacity(tot);
    unsafe { data.set_len(tot) };

    let mut offsets: Vec<u32> = vec![0u32; tsize + 1];
    madvise_hugepage(offsets.as_mut_ptr(), offsets.len());
    let mut nonempty: Vec<u64> = if k == 6 { vec![0u64; tsize.div_ceil(64)] } else { Vec::new() };

    let n_batches = tot.div_ceil(14_000_000).min(16);
    let batch_seqs = n.div_ceil(n_batches);

    let p1_slots: Vec<SyncCell<Vec<Vec<u16>>>> = (0..threads)
        .map(|_| SyncCell::new((0..nb).map(|_| Vec::new()).collect()))
        .collect();
    let p2_slots: Vec<SyncCell<Vec<Vec<u64>>>> = (0..threads)
        .map(|_| SyncCell::new((0..nb).map(|_| Vec::new()).collect()))
        .collect();
    let b_totals = SyncCell::new(vec![0usize; nb]);
    let b_off = SyncCell::new(vec![0usize; nb + 1]);
    let entries_cell: SyncCell<Vec<Entry>> = SyncCell::new(Vec::new());

    let dp = SendPtr(data.as_mut_ptr());
    let op = SendPtr(offsets.as_mut_ptr());
    let np = SendPtr(nonempty.as_mut_ptr());
    let off_ref = &off;
    let masked = AtomicUsize::new(0);
    let next_b = AtomicUsize::new(0);
    let barrier = Barrier::new(threads);
    let t_p1_end = SyncCell::new(0.0f64);

    std::thread::scope(|s| {
        for tid in 0..threads {
            let dp = &dp;
            let op = &op;
            let np = &np;
            let masked = &masked;
            let next_b = &next_b;
            let barrier = &barrier;
            let p1_slots = &p1_slots;
            let p2_slots = &p2_slots;
            let b_totals = &b_totals;
            let b_off = &b_off;
            let entries_cell = &entries_cell;
            let t_p1_end = &t_p1_end;
            s.spawn(move || {
                let mut mask_buf = Vec::new();
                let mut mask_scale = Vec::new();
                let mut local_masked = 0usize;
                let mut tmp: Vec<u64> = Vec::with_capacity(1024);
                let mut seen_km: Vec<u32> = Vec::new();
                let mut seen_gen: Vec<u16> = Vec::new();
                let mut gen_id = 0u16;

                // ---- Pass 1: Fused tantan mask + L1-hot k-mer counting ----
                for bi in 0..n_batches {
                    let b_lo = (bi * batch_seqs).min(n);
                    let b_hi = ((bi + 1) * batch_seqs).min(n);
                    if b_lo >= b_hi {
                        break;
                    }
                    let per = (b_hi - b_lo).div_ceil(threads);
                    let lo = (b_lo + tid * per).min(b_hi);
                    let hi = (b_lo + (tid + 1) * per).min(b_hi);
                    let my_b = unsafe { p1_slots[tid].get_mut() };
                    for v in my_b.iter_mut() {
                        v.clear();
                    }
                    for seq in lo..hi {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(dp.0.add(off_ref[seq]), off_ref[seq + 1] - off_ref[seq])
                        };
                        dst.copy_from_slice(t.seq(seq));
                        if m.tantan {
                            local_masked += tantan::mask_ws(dst, m.lr, m.min_prob, &mut mask_buf, &mut mask_scale);
                        }
                        if m.lower_case {
                            for (c, &r) in dst.iter_mut().zip(t.raw_seq(seq)) {
                                if r.is_ascii_lowercase() {
                                    *c = X;
                                    local_masked += 1;
                                }
                            }
                        }
                        target_kmers_packed_dedup(dst, pat, span, thr, diag, &mut seen_km, &mut seen_gen, &mut gen_id, &mut tmp);
                        for &kv in &tmp {
                            let km = (kv >> 16) as u32;
                            let b = (km >> bshift) as usize;
                            unsafe { my_b.get_unchecked_mut(b).push((km & bmask) as u16) };
                        }
                    }
                    if tid == 0 {
                        next_b.store(0, Ordering::Relaxed);
                    }
                    barrier.wait();

                    loop {
                        let b = next_b.fetch_add(1, Ordering::Relaxed);
                        if b >= nb {
                            break;
                        }
                        let km_base = b * blen;
                        let km_cnt = (tsize - km_base).min(blen);
                        let off_slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                        for slot in p1_slots.iter() {
                            let tb = unsafe { slot.get_ref() };
                            let v = &tb[b];
                            let vlen = v.len();
                            let vptr = v.as_ptr();
                            for idx in 0..vlen {
                                unsafe {
                                    if idx + 8 < vlen {
                                        let pk = *vptr.add(idx + 8) as usize;
                                        prefetch_l1(off_slice.as_ptr().add(pk));
                                    }
                                    let lo_k = *vptr.add(idx) as usize;
                                    *off_slice.get_unchecked_mut(lo_k) += 1;
                                }
                            }
                        }
                    }
                    barrier.wait();
                }
                // Release Pass-1 bucket memory before allocating `entries` (keeps RSS bounded!).
                {
                    let my_b = unsafe { p1_slots[tid].get_mut() };
                    *my_b = Vec::new();
                }
                masked.fetch_add(local_masked, Ordering::Relaxed);
                if tid == 0 {
                    unsafe { *t_p1_end.get_mut() = t0.elapsed().as_secs_f64() };
                    next_b.store(0, Ordering::Relaxed);
                }
                barrier.wait();

                // ---- Parallel bucket totals + prefix sum + nonempty bitset ----
                loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    let km_base = b * blen;
                    let km_cnt = (tsize - km_base).min(blen);
                    let off_slice = unsafe { std::slice::from_raw_parts(op.0.add(km_base), km_cnt) };
                    let mut sum = 0usize;
                    for &c in off_slice {
                        sum += c as usize;
                    }
                    unsafe { b_totals.get_mut()[b] = sum };
                }
                barrier.wait();
                if tid == 0 {
                    let bt = unsafe { b_totals.get_ref() };
                    let bo = unsafe { b_off.get_mut() };
                    let mut total = 0usize;
                    for (bo_slot, &bt_v) in bo.iter_mut().zip(bt.iter()) {
                        *bo_slot = total;
                        total += bt_v;
                    }
                    bo[nb] = total;
                    assert!(total < u32::MAX as usize, "prefilter index exceeds 2^32 entries; target splitting is not supported");
                    unsafe { *op.0.add(tsize) = total as u32 };
                    let ent = unsafe { entries_cell.get_mut() };
                    ent.reserve_exact(total);
                    unsafe { ent.set_len(total) };
                    madvise_hugepage(ent.as_mut_ptr(), total);
                    next_b.store(0, Ordering::Relaxed);
                }
                barrier.wait();

                let bo_ref = unsafe { b_off.get_ref() };
                let ep = SendPtr(unsafe { entries_cell.get_mut().as_mut_ptr() });
                loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    let km_base = b * blen;
                    let km_cnt = (tsize - km_base).min(blen);
                    let off_slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                    let mut sum = bo_ref[b] as u32;
                    let set_ne = k == 6;
                    for (i, c_ref) in off_slice.iter_mut().enumerate() {
                        let c = *c_ref;
                        *c_ref = sum;
                        sum += c;
                        if set_ne && c != 0 {
                            let km = km_base + i;
                            unsafe { *np.0.add(km >> 6) |= 1u64 << (km & 63) };
                        }
                    }
                }
                barrier.wait();

                // ---- Pass 2: Batched MSD scatter into `entries` ----
                for bi in 0..n_batches {
                    let b_lo = (bi * batch_seqs).min(n);
                    let b_hi = ((bi + 1) * batch_seqs).min(n);
                    if b_lo >= b_hi {
                        break;
                    }
                    let per = (b_hi - b_lo).div_ceil(threads);
                    let lo = (b_lo + tid * per).min(b_hi);
                    let hi = (b_lo + (tid + 1) * per).min(b_hi);
                    let my_b = unsafe { p2_slots[tid].get_mut() };
                    for v in my_b.iter_mut() {
                        v.clear();
                    }
                    for seq in lo..hi {
                        let sslice = unsafe {
                            std::slice::from_raw_parts(dp.0.add(off_ref[seq]), off_ref[seq + 1] - off_ref[seq])
                        };
                        target_kmers_packed_dedup(sslice, pat, span, thr, diag, &mut seen_km, &mut seen_gen, &mut gen_id, &mut tmp);
                        let seq32 = seq as u32;
                        for &kv in &tmp {
                            let km = (kv >> 16) as u32;
                            let pos = kv as u16;
                            let b = (km >> bshift) as usize;
                            unsafe { my_b.get_unchecked_mut(b).push(pack_rec(seq32, pos, km & bmask)) };
                        }
                    }
                    if tid == 0 {
                        next_b.store(0, Ordering::Relaxed);
                    }
                    barrier.wait();

                    loop {
                        let b = next_b.fetch_add(1, Ordering::Relaxed);
                        if b >= nb {
                            break;
                        }
                        let km_base = b * blen;
                        let km_cnt = (tsize - km_base).min(blen);
                        let cur_slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                        for slot in p2_slots.iter() {
                            let tb = unsafe { slot.get_ref() };
                            let v = &tb[b];
                            let vlen = v.len();
                            let vptr = v.as_ptr();
                            for idx in 0..vlen {
                                unsafe {
                                    if idx + 8 < vlen {
                                        let pk = (*vptr.add(idx + 8) & bmask as u64) as usize;
                                        prefetch_l1(cur_slice.as_ptr().add(pk));
                                    }
                                    let r = *vptr.add(idx);
                                    let lo_k = (r & bmask as u64) as usize;
                                    let slot_idx = *cur_slice.get_unchecked(lo_k) as usize;
                                    *cur_slice.get_unchecked_mut(lo_k) = (slot_idx + 1) as u32;
                                    let seq = (r >> 34) as u32;
                                    let pos = ((r >> 18) & 0xFFFF) as u16;
                                    *ep.0.add(slot_idx) = Entry { seq, pos };
                                }
                            }
                        }
                    }
                    barrier.wait();
                }
                {
                    let my_b = unsafe { p2_slots[tid].get_mut() };
                    *my_b = Vec::new();
                }
                if tid == 0 {
                    next_b.store(0, Ordering::Relaxed);
                }
                barrier.wait();

                // ---- Restore `offsets` starts via right-shift by 1 per bucket ----
                loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    let km_base = b * blen;
                    let km_cnt = (tsize - km_base).min(blen);
                    let slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                    for i in (1..km_cnt).rev() {
                        slice[i] = slice[i - 1];
                    }
                    slice[0] = bo_ref[b] as u32;
                }
            });
        }
    });

    let entries = entries_cell.0.into_inner();
    let total = entries.len();
    offsets[tsize] = total as u32;
    let t_p1 = t_p1_end.0.into_inner();
    (Lookup { data, off }, masked.into_inner(), KmerTable { offsets, nonempty, entries, masked_residues: 0 }, t_p1)
}

#[allow(clippy::too_many_arguments, clippy::uninit_vec)]
pub fn build_table(lookup: &Lookup, n: usize, k: usize, pat: &[usize], span: usize, thr: i32, diag: &[i8; ALPH], threads: usize) -> KmerTable {
    let tsize = pow20(k);
    let threads = threads.max(1).min(n.max(1));

    // Choose MSD shift so bucket count <= 256 and `bshift <= 18` for k <= 6 (L2/L3-resident counts).
    // For large DBs (>24M residues), use a 2-pass batched MSD build reusing ~128 MiB of bucket
    // scratch instead of materializing a ~1.6 GiB `t_buckets` alongside `entries` (~1.2 GiB).
    if k <= 6 && n < (1 << 30) {
        let bshift: u32 = if k == 5 { 14 } else { 16 };
        let bmask: u32 = (1u32 << bshift) - 1;
        let blen: usize = 1usize << bshift;
        let nb: usize = tsize.div_ceil(blen);

        // Choose number of sequence batches so transient `t_buckets` stays <= ~128 MiB.
        let est_entries = lookup.data.len();
        let n_batches = if est_entries > 24_000_000 {
            est_entries.div_ceil(14_000_000).min(16)
        } else {
            1
        };
        let batch_seqs = n.div_ceil(n_batches);

        if n_batches == 1 {
            // Small/medium DB: single-pass into `t_buckets`, zero re-extraction overhead.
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
                        let mut seen_km: Vec<u32> = Vec::new();
                        let mut seen_gen: Vec<u16> = Vec::new();
                        let mut gen_id = 0u16;
                        for seq in lo..hi {
                            target_kmers_packed_dedup(lookup.get(seq), pat, span, thr, diag, &mut seen_km, &mut seen_gen, &mut gen_id, &mut tmp);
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
            assert!(total < u32::MAX as usize, "prefilter index exceeds 2^32 entries; target splitting is not supported");

            let mut offsets: Vec<u32> = Vec::with_capacity(tsize + 1);
            unsafe { offsets.set_len(tsize + 1) };
            offsets[tsize] = total as u32;

            let mut nonempty: Vec<u64> = if k == 6 { vec![0u64; tsize.div_ceil(64)] } else { Vec::new() };

            let mut entries: Vec<Entry> = Vec::with_capacity(total);
            unsafe { entries.set_len(total) };

            let op = SendPtr(offsets.as_mut_ptr());
            let ep = SendPtr(entries.as_mut_ptr());
            let np = SendPtr(nonempty.as_mut_ptr());
            let tb_ref = &t_buckets;
            let bo_ref = &b_off;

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

        // Large DB (e.g. full Swiss-Prot): bounded-memory 2-pass batched MSD build.
        // Reuses one ~128 MiB `t_buckets` buffer across batches, saving ~1.7 GiB peak RSS!
        // Pass 1: count k-mer frequencies into `offsets[0..tsize]` using 2-byte `u16` km_lo buckets.
        let mut offsets: Vec<u32> = vec![0u32; tsize + 1];
        madvise_hugepage(offsets.as_mut_ptr(), offsets.len());
        let mut p1_buckets: Vec<Vec<Vec<u16>>> = (0..threads)
            .map(|_| (0..nb).map(|_| Vec::new()).collect())
            .collect();
        let op = SendPtr(offsets.as_mut_ptr());

        for bi in 0..n_batches {
            let b_lo = (bi * batch_seqs).min(n);
            let b_hi = ((bi + 1) * batch_seqs).min(n);
            if b_lo >= b_hi {
                break;
            }
            let per = (b_hi - b_lo).div_ceil(threads);
            std::thread::scope(|s| {
                for (t, buckets) in p1_buckets.iter_mut().enumerate() {
                    let lo = (b_lo + t * per).min(b_hi);
                    let hi = (b_lo + (t + 1) * per).min(b_hi);
                    s.spawn(move || {
                        for v in buckets.iter_mut() {
                            v.clear();
                        }
                        let mut tmp: Vec<u64> = Vec::with_capacity(1024);
                        let mut seen_km: Vec<u32> = Vec::new();
                        let mut seen_gen: Vec<u16> = Vec::new();
                        let mut gen_id = 0u16;
                        for seq in lo..hi {
                            target_kmers_packed_dedup(lookup.get(seq), pat, span, thr, diag, &mut seen_km, &mut seen_gen, &mut gen_id, &mut tmp);
                            for &kv in &tmp {
                                let km = (kv >> 16) as u32;
                                let b = (km >> bshift) as usize;
                                unsafe { buckets.get_unchecked_mut(b).push((km & bmask) as u16) };
                            }
                        }
                    });
                }
            });
            let p1_ref = &p1_buckets;
            let next_b = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    let op = &op;
                    let next_b = &next_b;
                    s.spawn(move || loop {
                        let b = next_b.fetch_add(1, Ordering::Relaxed);
                        if b >= nb {
                            break;
                        }
                        let km_base = b * blen;
                        let km_cnt = (tsize - km_base).min(blen);
                        let off_slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                        for tb in p1_ref {
                            for &lo in &tb[b] {
                                unsafe { *off_slice.get_unchecked_mut(lo as usize) += 1 };
                            }
                        }
                    });
                }
            });
        }
        drop(p1_buckets);

        // Prefix sum `offsets` in parallel per bucket + build `nonempty` bitset.
        let mut b_totals = vec![0usize; nb];
        let bt_ptr = SendPtr(b_totals.as_mut_ptr());
        let next_b = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                let op = &op;
                let bt_ptr = &bt_ptr;
                let next_b = &next_b;
                s.spawn(move || loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    let km_base = b * blen;
                    let km_cnt = (tsize - km_base).min(blen);
                    let off_slice = unsafe { std::slice::from_raw_parts(op.0.add(km_base), km_cnt) };
                    let mut sum = 0usize;
                    for &c in off_slice {
                        sum += c as usize;
                    }
                    unsafe { *bt_ptr.0.add(b) = sum };
                });
            }
        });
        let mut b_off = vec![0usize; nb + 1];
        let mut total = 0usize;
        for b in 0..nb {
            b_off[b] = total;
            total += b_totals[b];
        }
        b_off[nb] = total;
        assert!(total < u32::MAX as usize, "prefilter index exceeds 2^32 entries; target splitting is not supported");
        offsets[tsize] = total as u32;

        let mut nonempty: Vec<u64> = if k == 6 { vec![0u64; tsize.div_ceil(64)] } else { Vec::new() };
        let np = SendPtr(nonempty.as_mut_ptr());
        let bo_ref = &b_off;
        let next_b = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                let op = &op;
                let np = &np;
                let next_b = &next_b;
                s.spawn(move || loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    let km_base = b * blen;
                    let km_cnt = (tsize - km_base).min(blen);
                    let off_slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                    let mut sum = bo_ref[b] as u32;
                    let set_ne = k == 6;
                    for (i, c_ref) in off_slice.iter_mut().enumerate() {
                        let c = *c_ref;
                        *c_ref = sum;
                        sum += c;
                        if set_ne && c != 0 {
                            let km = km_base + i;
                            unsafe { *np.0.add(km >> 6) |= 1u64 << (km & 63) };
                        }
                    }
                });
            }
        });

        // Pass 2: Allocate `entries` once and scatter batches in strictly ascending sequence order,
        // mutating `offsets[km]` as write cursors (then shifting right by 1 afterwards!).
        let mut entries: Vec<Entry> = Vec::with_capacity(total);
        unsafe { entries.set_len(total) };
        madvise_hugepage(entries.as_mut_ptr(), total);
        let ep = SendPtr(entries.as_mut_ptr());

        let mut p2_buckets: Vec<Vec<Vec<u64>>> = (0..threads)
            .map(|_| (0..nb).map(|_| Vec::new()).collect())
            .collect();
        for bi in 0..n_batches {
            let b_lo = (bi * batch_seqs).min(n);
            let b_hi = ((bi + 1) * batch_seqs).min(n);
            if b_lo >= b_hi {
                break;
            }
            let per = (b_hi - b_lo).div_ceil(threads);
            std::thread::scope(|s| {
                for (t, buckets) in p2_buckets.iter_mut().enumerate() {
                    let lo = (b_lo + t * per).min(b_hi);
                    let hi = (b_lo + (t + 1) * per).min(b_hi);
                    s.spawn(move || {
                        for v in buckets.iter_mut() {
                            v.clear();
                        }
                        let mut tmp: Vec<u64> = Vec::with_capacity(1024);
                        let mut seen_km: Vec<u32> = Vec::new();
                        let mut seen_gen: Vec<u16> = Vec::new();
                        let mut gen_id = 0u16;
                        for seq in lo..hi {
                            target_kmers_packed_dedup(lookup.get(seq), pat, span, thr, diag, &mut seen_km, &mut seen_gen, &mut gen_id, &mut tmp);
                            let seq32 = seq as u32;
                            for &kv in &tmp {
                                let km = (kv >> 16) as u32;
                                let pos = kv as u16;
                                let b = (km >> bshift) as usize;
                                unsafe { buckets.get_unchecked_mut(b).push(pack_rec(seq32, pos, km & bmask)) };
                            }
                        }
                    });
                }
            });
            let p2_ref = &p2_buckets;
            let next_b = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    let op = &op;
                    let ep = &ep;
                    let next_b = &next_b;
                    s.spawn(move || loop {
                        let b = next_b.fetch_add(1, Ordering::Relaxed);
                        if b >= nb {
                            break;
                        }
                        let km_base = b * blen;
                        let km_cnt = (tsize - km_base).min(blen);
                        let cur_slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                        for tb in p2_ref {
                            for &r in &tb[b] {
                                let lo = (r & bmask as u64) as usize;
                                let slot = unsafe { *cur_slice.get_unchecked(lo) } as usize;
                                unsafe { *cur_slice.get_unchecked_mut(lo) = (slot + 1) as u32 };
                                let seq = (r >> 34) as u32;
                                let pos = ((r >> 18) & 0xFFFF) as u16;
                                unsafe { *ep.0.add(slot) = Entry { seq, pos } };
                            }
                        }
                    });
                }
            });
        }
        drop(p2_buckets);

        // Restore `offsets`: after Pass 2, `offsets[km]` holds the exclusive END of k-mer `km`,
        // so shifting right by 1 (`offsets[km] = old offsets[km-1]`, `offsets[0] = 0`) recovers exact CSR starts!
        let next_b = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                let op = &op;
                let next_b = &next_b;
                s.spawn(move || loop {
                    let b = next_b.fetch_add(1, Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    let km_base = b * blen;
                    let km_cnt = (tsize - km_base).min(blen);
                    let slice = unsafe { std::slice::from_raw_parts_mut(op.0.add(km_base), km_cnt) };
                    for i in (1..km_cnt).rev() {
                        slice[i] = slice[i - 1];
                    }
                    slice[0] = bo_ref[b] as u32;
                });
            }
        });
        offsets[tsize] = total as u32;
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
                let mut seen_km: Vec<u32> = Vec::new();
                let mut seen_gen: Vec<u16> = Vec::new();
                let mut gen_id = 0u16;
                for seq in lo..hi {
                    target_kmers_packed_dedup(lookup.get(seq), pat, span, thr, diag, &mut seen_km, &mut seen_gen, &mut gen_id, &mut tmp);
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
