//! Short-word (k-mer) encoding and the append-only inverted word table of representatives.

use std::collections::HashMap;
use std::ptr::NonNull;

/// Packed 4-byte posting: low 24 bits = local rep id (< 16,777,216), high 8 bits = count
/// clamped at 255 (`CNT_OVERFLOW`); exact counts >= 255 live in `Arena::big`.
pub const REP_MASK: u32 = 0x00ff_ffff;
pub const CNT_SHIFT: u32 = 24;
pub const CNT_OVERFLOW: u32 = 255;

#[inline(always)]
pub fn pack_posting(rep: u32, cnt: u32) -> u32 {
    debug_assert!(rep <= REP_MASK);
    debug_assert!(cnt >= 1);
    rep | (cnt.min(CNT_OVERFLOW) << CNT_SHIFT)
}

/// Borrowed view of one encoded sequence's sorted word list.
#[derive(Clone, Copy)]
pub struct WordSlice<'a> {
    pub codes: &'a [i32],
    pub counts: &'a [u32],
    pub skip: i32,
}

/// Sorted word list of one sequence in CD-HIT's layout: `codes` sorted ascending (words with
/// an N are -1 and sort first for nucleotides), `counts[k]` holds the multiplicity on the first
/// occurrence of each distinct word and 0 on the duplicates.
#[derive(Default, Clone)]
pub struct WordList {
    pub codes: Vec<i32>,
    pub counts: Vec<u32>,
    /// number of words containing N (nucleotides)
    pub skip: i32,
}

impl WordList {
    #[inline]
    pub fn as_slice(&self) -> WordSlice<'_> {
        WordSlice { codes: &self.codes, counts: &self.counts, skip: self.skip }
    }
}

/// Flat contiguous batch of encoded word lists allocated and freed on the calling thread,
/// avoiding per-sequence cross-thread heap churn across worker arenas.
#[derive(Default)]
pub struct WordBatch {
    pub offs: Vec<usize>,
    pub codes: Vec<i32>,
    pub counts: Vec<u32>,
    pub skips: Vec<i32>,
}

impl WordBatch {
    #[inline]
    pub fn len(&self) -> usize {
        self.skips.len()
    }
    #[inline]
    pub fn get(&self, k: usize) -> WordSlice<'_> {
        let a = self.offs[k];
        let b = self.offs[k + 1];
        WordSlice { codes: &self.codes[a..b], counts: &self.counts[a..b], skip: self.skips[k] }
    }
}

pub struct Encoder {
    pub naa: usize,
    pub pow: [i64; 13],
    pub est: bool,
    src: Vec<u32>,
    tmp: Vec<u32>,
    hist: Vec<u32>,
}

impl Encoder {
    pub fn new(naa: usize, est: bool) -> Encoder {
        let base: i64 = if est { 4 } else { 21 };
        let mut pow = [1i64; 13];
        for k in 1..13 {
            pow[k] = pow[k - 1] * base;
        }
        Encoder { naa, pow, est, src: Vec::new(), tmp: Vec::new(), hist: Vec::new() }
    }

    pub fn naan(&self) -> usize {
        self.pow[self.naa] as usize
    }

    /// EncodeWords / calc_ann_list into pre-allocated slices of length `s.len() - naa + 1`
    /// (or empty when `s.len() < naa`). Returns the count of skipped N-words.
    pub fn encode_into(&mut self, s: &[u8], codes: &mut [i32], counts: &mut [u32]) -> i32 {
        let naa = self.naa;
        let len = s.len();
        if len < naa {
            debug_assert!(codes.is_empty() && counts.is_empty());
            return 0;
        }
        let aan_no = len - naa + 1;
        debug_assert_eq!(codes.len(), aan_no);
        debug_assert_eq!(counts.len(), aan_no);
        let base = if self.est { 4i64 } else { 21i64 };
        let top = self.pow[naa - 1];
        let mut code: i64 = 0;
        for &c in &s[..naa - 1] {
            code = code * base + c as i64;
        }
        for j in 0..aan_no {
            code = code * base + s[j + naa - 1] as i64;
            codes[j] = code as i32;
            code -= s[j] as i64 * top;
        }
        let mut skip = 0i32;
        if self.est {
            let mut last_bad: isize = -1_000_000;
            for (j, &ch) in s.iter().enumerate().take(len) {
                if ch >= 4 {
                    last_bad = j as isize;
                }
                if j + 1 >= naa {
                    let w = j + 1 - naa;
                    if last_bad >= w as isize {
                        codes[w] = -1;
                    }
                }
            }
            skip = codes.iter().filter(|&&c| c == -1).count() as i32;
        }
        self.sort_codes(codes);
        counts.fill(1);
        for j in (1..aan_no).rev() {
            if codes[j] == codes[j - 1] {
                counts[j - 1] += counts[j];
                counts[j] = 0;
            }
        }
        skip
    }

    /// EncodeWords / calc_ann_list.
    pub fn encode(&mut self, s: &[u8], out: &mut WordList) {
        let len = s.len();
        if len < self.naa {
            out.codes.clear();
            out.counts.clear();
            out.skip = 0;
            return;
        }
        let aan_no = len - self.naa + 1;
        out.codes.resize(aan_no, 0);
        out.counts.resize(aan_no, 0);
        out.skip = self.encode_into(s, &mut out.codes, &mut out.counts);
    }

    fn sort_codes(&mut self, v: &mut [i32]) {
        if v.len() < 256 {
            v.sort_unstable();
            return;
        }
        // LSD radix sort on (code + 1) as u32, 11-bit digits
        let n = v.len();
        self.src.clear();
        self.src.reserve(n);
        self.src.extend(v.iter().map(|&c| (c + 1) as u32));
        self.tmp.resize(n, 0);
        let maxv = self.pow[self.naa] as u64 + 1;
        let bits = 64 - maxv.leading_zeros();
        let mut shift = 0;
        self.hist.resize(2048, 0);
        while shift < bits {
            self.hist.iter_mut().for_each(|h| *h = 0);
            for &x in &self.src {
                self.hist[((x >> shift) & 2047) as usize] += 1;
            }
            let mut sum = 0;
            for h in self.hist.iter_mut() {
                let t = *h;
                *h = sum;
                sum += t;
            }
            for &x in &self.src {
                let d = ((x >> shift) & 2047) as usize;
                self.tmp[self.hist[d] as usize] = x;
                self.hist[d] += 1;
            }
            std::mem::swap(&mut self.src, &mut self.tmp);
            shift += 11;
        }
        for (o, &x) in v.iter_mut().zip(self.src.iter()) {
            *o = x as i32 - 1;
        }
    }
}

const NIL: u32 = u32::MAX;

/// Large zeroed array backed by an anonymous mapping with transparent huge pages requested,
/// so random word lookups do not thrash the TLB.
pub struct HugeArr {
    ptr: *mut u64,
    len: usize,
    bytes: usize,
}

unsafe impl Send for HugeArr {}
unsafe impl Sync for HugeArr {}

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn mremap(old_address: *mut u8, old_size: usize, new_size: usize, flags: i32, ...) -> *mut u8;
}

/// Anonymous mmap-backed u32 buffer: bypasses glibc per-thread malloc arenas so large
/// arena arrays return pages directly to the OS on `release()` / `Drop`.
pub struct MmapU32 {
    ptr: *mut u32,
    len: usize,
    cap: usize,
    map_bytes: usize,
}

unsafe impl Send for MmapU32 {}
unsafe impl Sync for MmapU32 {}

impl Default for MmapU32 {
    fn default() -> MmapU32 {
        MmapU32 { ptr: NonNull::dangling().as_ptr(), len: 0, cap: 0, map_bytes: 0 }
    }
}

impl MmapU32 {
    pub fn new_zeroed(len: usize) -> MmapU32 {
        if len == 0 {
            return MmapU32::default();
        }
        let map_bytes = (len * 4 + 4095) & !4095;
        let p = unsafe { mmap(std::ptr::null_mut(), map_bytes, 3, 0x22, -1, 0) };
        if p as isize == -1 {
            panic!("mmap failed for {} bytes", map_bytes);
        }
        MmapU32 { ptr: p as *mut u32, len, cap: map_bytes / 4, map_bytes }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const u32 {
        self.ptr
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u32] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn extend_zeroed(&mut self, new_len: usize) {
        debug_assert!(new_len >= self.len);
        if new_len > self.cap {
            let want_cap = (self.cap * 2).max(new_len).max(16384);
            let new_bytes = (want_cap * 4 + 4095) & !4095;
            let p = if self.map_bytes == 0 {
                unsafe { mmap(std::ptr::null_mut(), new_bytes, 3, 0x22, -1, 0) }
            } else {
                #[cfg(target_os = "linux")]
                unsafe {
                    mremap(self.ptr as *mut u8, self.map_bytes, new_bytes, 1 /* MREMAP_MAYMOVE */)
                }
                #[cfg(not(target_os = "linux"))]
                unsafe {
                    let q = mmap(std::ptr::null_mut(), new_bytes, 3, 0x22, -1, 0);
                    if q as isize != -1 {
                        std::ptr::copy_nonoverlapping(self.ptr as *const u8, q, self.len * 4);
                        munmap(self.ptr as *mut u8, self.map_bytes);
                    }
                    q
                }
            };
            if p as isize == -1 {
                panic!("mmap/mremap failed for {} bytes", new_bytes);
            }
            self.ptr = p as *mut u32;
            self.cap = new_bytes / 4;
            self.map_bytes = new_bytes;
        }
        self.len = new_len;
    }

    /// Ensure capacity >= `new_len` discarding prior contents, growing via `mremap` to retain
    /// already-faulted physical pages and avoid repeated `munmap`/`mmap` page-fault storms.
    pub fn reset_for_write(&mut self, new_len: usize) {
        if new_len > self.cap {
            let new_bytes = (new_len * 4 + (64 << 10) - 1) & !((64 << 10) - 1);
            let p = if self.map_bytes == 0 {
                unsafe { mmap(std::ptr::null_mut(), new_bytes, 3, 0x22, -1, 0) }
            } else {
                #[cfg(target_os = "linux")]
                unsafe {
                    mremap(self.ptr as *mut u8, self.map_bytes, new_bytes, 1 /* MREMAP_MAYMOVE */)
                }
                #[cfg(not(target_os = "linux"))]
                {
                    self.release();
                    unsafe { mmap(std::ptr::null_mut(), new_bytes, 3, 0x22, -1, 0) }
                }
            };
            if p as isize == -1 {
                panic!("mmap/mremap failed for {} bytes", new_bytes);
            }
            self.ptr = p as *mut u32;
            self.cap = new_bytes / 4;
            self.map_bytes = new_bytes;
        }
        self.len = new_len;
    }

    /// Return any excess tail pages past `self.len` to the OS immediately so RSS never
    /// inflates when a recycled staging mapping is swapped into a smaller arena.
    pub fn trim_tail_pages(&mut self) {
        if self.map_bytes == 0 {
            return;
        }
        let used_bytes = (self.len * 4 + 4095) & !4095;
        if used_bytes < self.map_bytes {
            unsafe {
                madvise((self.ptr as *mut u8).add(used_bytes), self.map_bytes - used_bytes, 4 /* MADV_DONTNEED */);
            }
        }
    }

    pub fn release(&mut self) {
        if self.map_bytes != 0 {
            unsafe {
                munmap(self.ptr as *mut u8, self.map_bytes);
            }
            self.ptr = NonNull::dangling().as_ptr();
            self.len = 0;
            self.cap = 0;
            self.map_bytes = 0;
        }
    }
}

impl Drop for MmapU32 {
    fn drop(&mut self) {
        self.release();
    }
}

impl HugeArr {
    pub fn new(len: usize, fill: u64) -> HugeArr {
        let bytes = (len.max(1) * 8 + (2 << 20) - 1) & !((2 << 20) - 1);
        let p = unsafe { mmap(std::ptr::null_mut(), bytes, 3, 0x22, -1, 0) };
        if p as isize == -1 {
            panic!("mmap failed for {} bytes", bytes);
        }
        unsafe {
            madvise(p, bytes, 14);
        }
        let a = HugeArr { ptr: p as *mut u64, len, bytes };
        if fill != 0 {
            for i in 0..len {
                unsafe { *a.ptr.add(i) = fill };
            }
        }
        a
    }
    #[inline(always)]
    pub fn get(&self, i: usize) -> u64 {
        debug_assert!(i < self.len);
        unsafe { *self.ptr.add(i) }
    }
    #[inline(always)]
    pub fn set(&mut self, i: usize, v: u64) {
        debug_assert!(i < self.len);
        unsafe { *self.ptr.add(i) = v }
    }
    #[inline(always)]
    pub fn addr(&self, i: usize) -> *const u64 {
        unsafe { self.ptr.add(i) }
    }
}

impl Drop for HugeArr {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr as *mut u8, self.bytes);
        }
    }
}

#[inline(always)]
pub fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
}

pub const NARENA: usize = 256;
const OFF_BITS: u32 = 24;
const OFF_MASK: u32 = (1 << OFF_BITS) - 1;
const HT_CNT_SHIFT: u32 = 48;
const HT_HEAD_SHIFT: u32 = 24;
const HT_OFF_MASK: u64 = (1u64 << 24) - 1;

/// Per-thread reusable flat scatter buffer for `WordTable::add_batch`.
struct ScatterBuf {
    offs: [u32; NARENA + 1],
    buf: Vec<(u32, u32)>,
    bigs: Vec<(u32, u32, u32)>,
}

impl Default for ScatterBuf {
    fn default() -> ScatterBuf {
        ScatterBuf { offs: [0; NARENA + 1], buf: Vec::new(), bigs: Vec::new() }
    }
}

/// Posting blocks of one word range: [next, len | cap<<16, packed_posting*], 4-u32 aligned.
#[derive(Default)]
pub struct Arena {
    data: MmapU32,
    touched: Vec<u32>,
    fresh_postings: usize,
    /// frozen CSR part: word range [lo, hi), offsets (postings) and packed u32 postings
    lo: usize,
    hi: usize,
    foff: MmapU32,
    fdata: MmapU32,
    /// exact counts for rare postings with count >= 255: (word, local_rep) -> count
    big: HashMap<(u32, u32), u32>,
}

/// Append-only inverted index word -> [packed(rep, count)] keeping insertion order per word.
/// The word space is split into `NARENA` contiguous ranges, each with its own block arena,
/// so bulk insertion runs in parallel without locks.
/// `ht[w]` layout:
/// - `0` (`EMPTY`): no fresh postings;
/// - `cnt == 1` (`bits 48..63 == 1`): single inline packed posting in low 32 bits;
/// - `cnt >= 2` (`bits 48..63 == fresh_len.min(65535)`): `head_off24 << 24 | tail_off24`
///   inside `arenas[arena_of(w)].data`.
pub struct WordTable {
    ht: HugeArr,
    arenas: Vec<Arena>,
    scatter: Vec<ScatterBuf>,
    naan: usize,
    /// Fixed-point multiplier for division-free `arena_of(w)`: `floor(w * recip / 2^64)`.
    recip: u64,
    has_frozen: bool,
    fresh: usize,
    /// exclusive upper bound on local rep ids currently present in any frozen `fdata`
    frozen_max_rep: usize,
    /// exclusive upper bound on local rep ids inserted since last reset/compact
    max_rep_seen: usize,
    /// total number of (word, rep) entries, CD-HIT's `WordTable::size`
    pub size: usize,
}

const EMPTY: u64 = 0;
/// Sentinel block ref returned in `WordMeta::head` / `Index::head` for a single inline posting.
const INLINE_TAG: u32 = u32::MAX - 1;

struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0
    }
}

impl WordTable {
    pub fn new(naan: usize) -> WordTable {
        let mut arenas: Vec<Arena> = (0..NARENA).map(|_| Arena::default()).collect();
        let recip = if naan <= 1 {
            0
        } else {
            (((NARENA as u128) << 64) / naan as u128).min(u64::MAX as u128) as u64
        };
        let arena_fn = |w: usize| -> usize {
            if naan <= 1 {
                0
            } else {
                (((w as u128) * (recip as u128)) >> 64).min((NARENA - 1) as u128) as usize
            }
        };
        // Compute contiguous [lo, hi) bounds matching arena_fn monotonically.
        let mut cur = 0usize;
        for (a, ar) in arenas.iter_mut().enumerate() {
            ar.lo = cur;
            let hi = if a + 1 == NARENA {
                naan
            } else {
                // binary search first w in [cur, naan) with arena_fn(w) > a
                let mut l = cur;
                let mut r = naan;
                while l < r {
                    let m = l + (r - l) / 2;
                    if arena_fn(m) <= a {
                        l = m + 1;
                    } else {
                        r = m;
                    }
                }
                l
            };
            ar.hi = hi;
            cur = hi;
        }
        let t = WordTable {
            ht: HugeArr::new(naan, EMPTY),
            arenas,
            scatter: Vec::new(),
            naan,
            recip,
            has_frozen: false,
            size: 0,
            fresh: 0,
            frozen_max_rep: 0,
            max_rep_seen: 0,
        };
        for w in [0usize, naan / 3, naan.saturating_sub(1)] {
            let a = t.arena_of(w);
            debug_assert!(w >= t.arenas[a].lo && w < t.arenas[a].hi);
        }
        t
    }

    /// postings in the chained (not yet frozen) part
    pub fn fresh_size(&self) -> usize {
        self.fresh
    }

    /// total u32 words currently held in uncompacted arena block buffers
    pub fn fresh_words(&self) -> usize {
        self.arenas.iter().map(|ar| ar.data.len()).sum()
    }

    /// Move all chained postings into the contiguous per-arena CSR, optionally dropping /
    /// renumbering local ids through `remap` (u32::MAX = drop).
    /// When `remap.is_none()`, uses `ar.fresh_postings` to size `staging` upfront and merges
    /// frozen + fresh postings in a single pass updating `ar.foff` in place.
    pub fn freeze(&mut self, remap: Option<&[u32]>, threads: usize) {
        let frozen_id = match remap {
            None => true,
            Some(m) => (0..self.frozen_max_rep).all(|r| r < m.len() && m[r] == r as u32),
        };
        if self.size >= 80_000_000 && !self.scatter.is_empty() {
            self.scatter.clear();
            self.scatter.shrink_to_fit();
        }
        let mut arena_order: [usize; NARENA] = std::array::from_fn(|a| a);
        let arena_work: [usize; NARENA] = std::array::from_fn(|a| {
            let ar = &self.arenas[a];
            ar.fdata.len() + ar.fresh_postings
        });
        arena_order.sort_unstable_by(|&a, &b| arena_work[b].cmp(&arena_work[a]));

        let ht = SendPtr(&self.ht as *const HugeArr as *mut HugeArr);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let arenas = SendPtr(self.arenas.as_mut_ptr());
        let kept = std::sync::atomic::AtomicUsize::new(0);
        let ft = threads.clamp(1, 16).min(NARENA);
        crate::par::par_threads(ft, &|_tid: usize| {
            let mut nfoff: Vec<u32> = Vec::new();
            let mut staging = MmapU32::default();
            loop {
                let ord_i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ord_i >= NARENA {
                    break;
                }
                let a = arena_order[ord_i];
                let ar = unsafe { &mut *arenas.get().add(a) };
                let htm = unsafe { &mut *ht.get() };
                if remap.is_none() {
                    if ar.fresh_postings == 0 {
                        kept.fetch_add(ar.fdata.len(), std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                    let range = ar.hi - ar.lo;
                    let has_frozen = !ar.foff.is_empty();
                    let old_fdata = ar.fdata.as_slice();
                    let old_data = ar.data.as_slice();
                    let total = old_fdata.len() + ar.fresh_postings;
                    staging.reset_for_write(total);
                    let dst = staging.as_mut_slice();
                    if !has_frozen {
                        ar.foff = MmapU32::new_zeroed(range + 1);
                    }
                    let foff = ar.foff.as_mut_slice();
                    foff[0] = 0;
                    let mut prev_old_s = 0usize;
                    let mut out_pos = 0usize;
                    for w in ar.lo..ar.hi {
                        let wi = w - ar.lo;
                        if has_frozen {
                            let old_e = unsafe { *foff.get_unchecked(wi + 1) } as usize;
                            let n = old_e - prev_old_s;
                            if n > 0 {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        old_fdata.as_ptr().add(prev_old_s),
                                        dst.as_mut_ptr().add(out_pos),
                                        n,
                                    );
                                }
                                out_pos += n;
                            }
                            prev_old_s = old_e;
                        }
                        let v = htm.get(w);
                        if v != EMPTY {
                            let cnt = (v >> HT_CNT_SHIFT) as u32;
                            if cnt == 1 {
                                unsafe { *dst.get_unchecked_mut(out_pos) = v as u32 };
                                out_pos += 1;
                            } else {
                                let mut b = Self::bref(a, (((v >> HT_HEAD_SHIFT) & HT_OFF_MASK) as usize) * 4);
                                while b != NIL {
                                    let off = (b & OFF_MASK) as usize * 4;
                                    let len = (old_data[off + 1] & 0xffff) as usize;
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            old_data.as_ptr().add(off + 2),
                                            dst.as_mut_ptr().add(out_pos),
                                            len,
                                        );
                                    }
                                    out_pos += len;
                                    b = old_data[off];
                                }
                            }
                            htm.set(w, EMPTY);
                        }
                        unsafe { *foff.get_unchecked_mut(wi + 1) = out_pos as u32 };
                    }
                    debug_assert_eq!(out_pos, total);
                    std::mem::swap(&mut ar.fdata, &mut staging);
                    ar.fdata.trim_tail_pages();
                    ar.data.release();
                    ar.touched = Vec::new();
                    ar.fresh_postings = 0;
                    kept.fetch_add(total, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                if ar.touched.is_empty() && frozen_id {
                    kept.fetch_add(ar.fdata.len(), std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                let range = ar.hi - ar.lo;
                let has_frozen = !ar.foff.is_empty();
                let old_foff = ar.foff.as_slice();
                let old_fdata = ar.fdata.as_slice();
                let old_data = ar.data.as_slice();
                nfoff.resize(range + 1, 0);
                nfoff[0] = 0;
                let mut total = 0usize;
                for w in ar.lo..ar.hi {
                    let wi = w - ar.lo;
                    if has_frozen {
                        let s = old_foff[wi] as usize;
                        let e = old_foff[wi + 1] as usize;
                        if frozen_id {
                            total += e - s;
                        } else if let Some(m) = remap {
                            for &p in &old_fdata[s..e] {
                                if unsafe { *m.get_unchecked((p & REP_MASK) as usize) } != u32::MAX {
                                    total += 1;
                                }
                            }
                        }
                    }
                    let v = htm.get(w);
                    if v != EMPTY {
                        let cnt = (v >> HT_CNT_SHIFT) as u32;
                        if cnt == 1 {
                            let p = v as u32;
                            match remap {
                                None => total += 1,
                                Some(m) => {
                                    if unsafe { *m.get_unchecked((p & REP_MASK) as usize) } != u32::MAX {
                                        total += 1;
                                    }
                                }
                            }
                        } else {
                            let mut b = Self::bref(a, (((v >> HT_HEAD_SHIFT) & HT_OFF_MASK) as usize) * 4);
                            while b != NIL {
                                let off = (b & OFF_MASK) as usize * 4;
                                let len = (old_data[off + 1] & 0xffff) as usize;
                                match remap {
                                    None => total += len,
                                    Some(m) => {
                                        for &p in &old_data[off + 2..off + 2 + len] {
                                            if unsafe { *m.get_unchecked((p & REP_MASK) as usize) } != u32::MAX {
                                                total += 1;
                                            }
                                        }
                                    }
                                }
                                b = old_data[off];
                            }
                        }
                    }
                    nfoff[wi + 1] = total as u32;
                }
                if total == 0 {
                    for &w in &ar.touched {
                        htm.set(w as usize, EMPTY);
                    }
                    ar.fdata.release();
                    ar.foff.release();
                    ar.data.release();
                    ar.touched = Vec::new();
                    ar.fresh_postings = 0;
                    ar.big.clear();
                    ar.big.shrink_to_fit();
                    continue;
                }
                staging.reset_for_write(total);
                let dst = staging.as_mut_slice();
                let mut out_pos = 0usize;
                for w in ar.lo..ar.hi {
                    let wi = w - ar.lo;
                    if has_frozen {
                        let s = old_foff[wi] as usize;
                        let e = old_foff[wi + 1] as usize;
                        if frozen_id {
                            let n = e - s;
                            dst[out_pos..out_pos + n].copy_from_slice(&old_fdata[s..e]);
                            out_pos += n;
                        } else if let Some(m) = remap {
                            for &p in &old_fdata[s..e] {
                                let r2 = unsafe { *m.get_unchecked((p & REP_MASK) as usize) };
                                if r2 != u32::MAX {
                                    dst[out_pos] = (p & 0xff00_0000) | r2;
                                    out_pos += 1;
                                }
                            }
                        }
                    }
                    let v = htm.get(w);
                    if v != EMPTY {
                        let cnt = (v >> HT_CNT_SHIFT) as u32;
                        if cnt == 1 {
                            let p = v as u32;
                            match remap {
                                None => {
                                    dst[out_pos] = p;
                                    out_pos += 1;
                                }
                                Some(m) => {
                                    let r2 = unsafe { *m.get_unchecked((p & REP_MASK) as usize) };
                                    if r2 != u32::MAX {
                                        dst[out_pos] = (p & 0xff00_0000) | r2;
                                        out_pos += 1;
                                    }
                                }
                            }
                        } else {
                            let mut b = Self::bref(a, (((v >> HT_HEAD_SHIFT) & HT_OFF_MASK) as usize) * 4);
                            while b != NIL {
                                let off = (b & OFF_MASK) as usize * 4;
                                let len = (old_data[off + 1] & 0xffff) as usize;
                                match remap {
                                    None => {
                                        dst[out_pos..out_pos + len].copy_from_slice(&old_data[off + 2..off + 2 + len]);
                                        out_pos += len;
                                    }
                                    Some(m) => {
                                        for &p in &old_data[off + 2..off + 2 + len] {
                                            let r2 = unsafe { *m.get_unchecked((p & REP_MASK) as usize) };
                                            if r2 != u32::MAX {
                                                dst[out_pos] = (p & 0xff00_0000) | r2;
                                                out_pos += 1;
                                            }
                                        }
                                    }
                                }
                                b = old_data[off];
                            }
                        }
                        htm.set(w, EMPTY);
                    }
                }
                debug_assert_eq!(out_pos, total);
                if let Some(m) = remap {
                    if !ar.big.is_empty() {
                        let mut nbig = HashMap::new();
                        for ((w, r), c) in ar.big.drain() {
                            let r2 = m[r as usize];
                            if r2 != u32::MAX {
                                nbig.insert((w, r2), c);
                            }
                        }
                        ar.big = nbig;
                    }
                }
                if ar.foff.len() != range + 1 {
                    ar.foff = MmapU32::new_zeroed(range + 1);
                }
                ar.foff.as_mut_slice().copy_from_slice(&nfoff[..range + 1]);
                std::mem::swap(&mut ar.fdata, &mut staging);
                ar.fdata.trim_tail_pages();
                ar.data.release();
                ar.touched = Vec::new();
                ar.fresh_postings = 0;
                kept.fetch_add(total, std::sync::atomic::Ordering::Relaxed);
            }
            staging.release();
        });
        self.size = kept.into_inner();
        self.has_frozen = self.arenas.iter().any(|ar| !ar.foff.is_empty());
        self.fresh = 0;
        self.frozen_max_rep = match remap {
            None => self.max_rep_seen,
            Some(m) => m.iter().copied().filter(|&x| x != u32::MAX).max().map_or(0, |x| x as usize + 1),
        };
        self.max_rep_seen = self.frozen_max_rep;
    }

    #[inline(always)]
    pub fn arena_of(&self, w: usize) -> usize {
        if self.naan <= 1 {
            return 0;
        }
        (((w as u128) * (self.recip as u128)) >> 64).min((NARENA - 1) as u128) as usize
    }

    pub fn clear(&mut self) {
        self.clear_par(1);
    }

    pub fn clear_par(&mut self, threads: usize) {
        let total: usize = self.arenas.iter().map(|a| a.touched.len()).sum();
        if threads <= 1 || total < 50_000 {
            for ar in self.arenas.iter_mut() {
                for &w in &ar.touched {
                    self.ht.set(w as usize, EMPTY);
                }
                ar.touched = Vec::new();
                ar.fresh_postings = 0;
                ar.data.release();
                ar.foff.release();
                ar.fdata.release();
                ar.big.clear();
                ar.big.shrink_to_fit();
            }
        } else {
            let ht = SendPtr(&self.ht as *const HugeArr as *mut HugeArr);
            let next = std::sync::atomic::AtomicUsize::new(0);
            let arenas = SendPtr(self.arenas.as_mut_ptr());
            crate::par::par_threads(threads.min(NARENA), &|_tid: usize| loop {
                let a = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if a >= NARENA {
                    break;
                }
                let ar = unsafe { &mut *arenas.get().add(a) };
                for &w in &ar.touched {
                    unsafe { (*ht.get()).set(w as usize, EMPTY) };
                }
                ar.touched = Vec::new();
                ar.fresh_postings = 0;
                ar.data.release();
                ar.foff.release();
                ar.fdata.release();
                ar.big.clear();
                ar.big.shrink_to_fit();
            });
        }
        self.scatter.clear();
        self.scatter.shrink_to_fit();
        self.size = 0;
        self.has_frozen = false;
        self.fresh = 0;
        self.frozen_max_rep = 0;
        self.max_rep_seen = 0;
    }

    #[inline(always)]
    fn bref(a: usize, off: usize) -> u32 {
        debug_assert!(off.is_multiple_of(4) && (off / 4) < (OFF_MASK as usize - 1));
        ((a as u32) << OFF_BITS) | (off / 4) as u32
    }

    #[inline]
    fn push_packed(ht: &HugeArr, ar: &mut Arena, a: usize, w: usize, packed: u32) {
        ar.fresh_postings += 1;
        let ht = ht as *const HugeArr as *mut HugeArr;
        let cur = unsafe { (*ht).get(w) };
        if cur == EMPTY {
            // Inline the 1st fresh posting directly in `ht[w]` (zero `ar.data` allocation!).
            unsafe { (*ht).set(w, (1u64 << HT_CNT_SHIFT) | packed as u64) };
            ar.touched.push(w as u32);
            return;
        }
        let data = &mut ar.data;
        let cnt = (cur >> HT_CNT_SHIFT) as u32;
        if cnt == 1 {
            // Promote 1 inline posting + new posting into a full 2-slot block.
            let p0 = cur as u32;
            let off = data.len();
            data.extend_zeroed(off + 4);
            let s = data.as_mut_slice();
            s[off] = NIL;
            s[off + 1] = 2 | (2 << 16);
            s[off + 2] = p0;
            s[off + 3] = packed;
            let off24 = (off / 4) as u64;
            debug_assert!(off24 < HT_OFF_MASK - 1);
            unsafe { (*ht).set(w, (2u64 << HT_CNT_SHIFT) | (off24 << HT_HEAD_SHIFT) | off24) };
            return;
        }
        let ncnt = (cnt + 1).min(u16::MAX as u32) as u64;
        let t = ((cur & HT_OFF_MASK) as usize) * 4;
        let s = data.as_mut_slice();
        let lc = s[t + 1];
        let (len, cap) = (lc & 0xffff, lc >> 16);
        if len < cap {
            s[t + 2 + len as usize] = packed;
            s[t + 1] = (len + 1) | (cap << 16);
            unsafe { (*ht).set(w, (ncnt << HT_CNT_SHIFT) | (cur & 0x0000_ffff_ffff_ffff)) };
            return;
        }
        let ncap = ((cap + 2) * 2 - 2).min(4094);
        let words = (2 + ncap as usize + 3) & !3;
        let off = data.len();
        data.extend_zeroed(off + words);
        let s = data.as_mut_slice();
        s[off] = NIL;
        s[off + 1] = 1 | (ncap << 16);
        s[off + 2] = packed;
        let r = Self::bref(a, off);
        s[t] = r;
        let off24 = (off / 4) as u64;
        debug_assert!(off24 < HT_OFF_MASK - 1);
        unsafe { (*ht).set(w, (ncnt << HT_CNT_SHIFT) | (cur & 0x0000_ffff_ff00_0000) | off24) };
    }

    #[inline]
    fn push_into(ht: &HugeArr, ar: &mut Arena, a: usize, w: usize, rep: u32, cnt: u32) {
        debug_assert!(rep <= REP_MASK);
        if cnt >= CNT_OVERFLOW {
            ar.big.insert((w as u32, rep), cnt);
        }
        Self::push_packed(ht, ar, a, w, pack_posting(rep, cnt));
    }

    /// AddWordCounts for one representative (sequential path).
    pub fn add_slice(&mut self, rep: u32, wl: WordSlice<'_>) {
        self.max_rep_seen = self.max_rep_seen.max(rep as usize + 1);
        for (k, &c) in wl.counts.iter().enumerate() {
            if c != 0 {
                let w = wl.codes[k];
                if w < 0 {
                    continue;
                }
                let a = self.arena_of(w as usize);
                Self::push_into(&self.ht, &mut self.arenas[a], a, w as usize, rep, c);
                self.size += 1;
                self.fresh += 1;
            }
        }
    }

    pub fn add(&mut self, rep: u32, wl: &WordList) {
        self.add_slice(rep, wl.as_slice());
    }

    /// Insert a flat `WordBatch` (`k` gets local id `first + k`) in parallel.
    #[allow(dead_code)]
    pub fn add_batch(&mut self, first: u32, batch: &WordBatch, threads: usize) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        let subset: Vec<usize> = (0..n).collect();
        self.add_batch_subset(first, batch, &subset, threads);
    }

    /// Insert a selected subset of `WordBatch` entries (`subset[k]` gets local id `first + k`)
    /// in parallel, sorting arenas by descending work to prevent straggler tails.
    pub fn add_batch_subset(&mut self, first: u32, batch: &WordBatch, subset: &[usize], threads: usize) {
        let n = subset.len();
        if n == 0 {
            return;
        }
        self.max_rep_seen = self.max_rep_seen.max(first as usize + n);
        let threads = threads.max(1);
        if threads == 1 || n < 8 {
            for (k, &bi) in subset.iter().enumerate() {
                self.add_slice(first + k as u32, batch.get(bi));
            }
            return;
        }
        const MAX_SUB_WORDS: usize = 1_000_000;
        let mut sub_lo = 0usize;
        while sub_lo < n {
            let mut sub_words = batch.get(subset[sub_lo]).codes.len();
            let mut sub_hi = sub_lo + 1;
            while sub_hi < n {
                let wlen = batch.get(subset[sub_hi]).codes.len();
                if sub_words + wlen > MAX_SUB_WORDS {
                    break;
                }
                sub_words += wlen;
                sub_hi += 1;
            }
            let sub_n = sub_hi - sub_lo;
            if sub_n < 8 {
                for (k, &bi) in subset[sub_lo..sub_hi].iter().enumerate() {
                    self.add_slice(first + (sub_lo + k) as u32, batch.get(bi));
                }
                sub_lo = sub_hi;
                continue;
            }
            let nchunk = threads.min(crate::par::pool().threads()).max(1).min(sub_n);
            if self.scatter.len() < nchunk {
                self.scatter.resize_with(nchunk, ScatterBuf::default);
            }
            let per = sub_n.div_ceil(nchunk);
            let naan = self.naan;
            let recip = self.recip;
            let arena_of = move |w: usize| -> usize {
                if naan <= 1 {
                    0
                } else {
                    (((w as u128) * (recip as u128)) >> 64).min((NARENA - 1) as u128) as usize
                }
            };
            let slotsp = SendPtr(self.scatter.as_mut_ptr());
            crate::par::par_threads(nchunk, &|c: usize| {
                let sb = unsafe { &mut *slotsp.get().add(c) };
                sb.bigs.clear();
                let lo = (sub_lo + c * per).min(sub_hi);
                let hi = (sub_lo + (c + 1) * per).min(sub_hi);
                let mut cnt = [0u32; NARENA];
                for &bi in &subset[lo..hi] {
                    let wl = batch.get(bi);
                    for (&cn, &w) in wl.counts.iter().zip(wl.codes.iter()) {
                        if cn != 0 && w >= 0 {
                            cnt[arena_of(w as usize)] += 1;
                        }
                    }
                }
                let mut sum = 0u32;
                for (o, &c) in sb.offs[..NARENA].iter_mut().zip(cnt.iter()) {
                    *o = sum;
                    sum += c;
                }
                sb.offs[NARENA] = sum;
                let tot = sum as usize;
                if sb.buf.len() < tot {
                    sb.buf.resize(tot, (0, 0));
                }
                let mut cur = [0u32; NARENA];
                cur.copy_from_slice(&sb.offs[..NARENA]);
                let bptr = sb.buf.as_mut_ptr();
                for (off_k, &bi) in subset[lo..hi].iter().enumerate() {
                    let wl = batch.get(bi);
                    let rep = first + (lo + off_k) as u32;
                    for (&cn, &w) in wl.counts.iter().zip(wl.codes.iter()) {
                        if cn != 0 && w >= 0 {
                            let wu = w as u32;
                            let packed = pack_posting(rep, cn);
                            if cn >= CNT_OVERFLOW {
                                sb.bigs.push((wu, rep, cn));
                            }
                            let a = arena_of(wu as usize);
                            let idx = cur[a] as usize;
                            cur[a] = (idx + 1) as u32;
                            unsafe { *bptr.add(idx) = (wu, packed) };
                        }
                    }
                }
            });
            let mut total = 0usize;
            let mut arena_work = [0u32; NARENA];
            for sb in &self.scatter[..nchunk] {
                total += sb.offs[NARENA] as usize;
                for (a, slot) in arena_work.iter_mut().enumerate() {
                    *slot += sb.offs[a + 1] - sb.offs[a];
                }
                if !sb.bigs.is_empty() {
                    for &(w, rep, cn) in &sb.bigs {
                        let a = arena_of(w as usize);
                        self.arenas[a].big.insert((w, rep), cn);
                    }
                }
            }
            let mut arena_order: [usize; NARENA] = std::array::from_fn(|a| a);
            arena_order.sort_unstable_by(|&a, &b| arena_work[b].cmp(&arena_work[a]));
            let next = std::sync::atomic::AtomicUsize::new(0);
            let arenas = SendPtr(self.arenas.as_mut_ptr());
            let ht = &self.ht;
            let scatter = &self.scatter[..nchunk];
            crate::par::par_threads(threads.min(NARENA), &|_tid: usize| loop {
                let ord_i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ord_i >= NARENA {
                    break;
                }
                let a = arena_order[ord_i];
                if arena_work[a] == 0 {
                    break;
                }
                let ar = unsafe { &mut *arenas.get().add(a) };
                for sb in scatter.iter() {
                    let s = sb.offs[a] as usize;
                    let e = sb.offs[a + 1] as usize;
                    if s == e {
                        continue;
                    }
                    let v = &sb.buf[s..e];
                    let vn = v.len();
                    for k in 0..vn {
                        if k + 16 < vn {
                            prefetch(ht.addr(unsafe { v.get_unchecked(k + 16) }.0 as usize));
                        }
                        let (w, packed) = unsafe { *v.get_unchecked(k) };
                        WordTable::push_packed(ht, ar, a, w as usize, packed);
                    }
                }
            });
            self.size += total;
            self.fresh += total;
            sub_lo = sub_hi;
        }
    }

    #[allow(dead_code)]
    pub fn compact(&mut self, remap: &[u32], threads: usize) {
        self.freeze(Some(remap), threads);
    }

    #[inline(always)]
    fn frozen_run(&self, w: usize) -> (usize, usize, usize) {
        let a = self.arena_of(w);
        let ar = unsafe { self.arenas.get_unchecked(a) };
        if ar.foff.is_empty() {
            return (a, 0, 0);
        }
        let i = w - ar.lo;
        let foff = ar.foff.as_slice();
        (a, foff[i] as usize, foff[i + 1] as usize)
    }

    #[inline(always)]
    pub fn head_addr(&self, w: usize) -> *const u64 {
        self.ht.addr(w)
    }

    #[inline(always)]
    pub fn block_addr(&self, b: u32) -> *const u32 {
        let a = (b >> OFF_BITS) as usize;
        unsafe { self.arenas.get_unchecked(a).data.as_ptr().add((b & OFF_MASK) as usize * 4) }
    }

    /// Visit the packed postings of block chain starting at `b`.
    #[inline(always)]
    pub fn chain(&self, mut b: u32, mut f: impl FnMut(&[u32]) -> bool) {
        while b != NIL {
            let p = self.block_addr(b);
            let len = unsafe { *p.add(1) & 0xffff } as usize;
            let seg = unsafe { std::slice::from_raw_parts(p.add(2), len) };
            if !f(seg) {
                return;
            }
            b = unsafe { *p };
        }
    }
}

/// Direct handle to one word's posting storage resolved in a single lookup.
#[derive(Clone, Copy)]
pub struct WordMeta {
    pub fptr: *const u32,
    pub flen: u32,
    /// `u32::MAX` if no chained blocks, `u32::MAX - 1` if `inline_p` holds 1 inline posting,
    /// else arena block reference `head`.
    pub head: u32,
    pub inline_p: u32,
    /// Exact frozen count plus fast O(1) fresh-tail estimate for shortest-list-first sorting.
    pub est_len: u32,
}

// SAFETY: `WordMeta` is only populated and consumed transiently inside `Worker::count`
// while `&WordTable` is borrowed, and `Worker::qitems` is cleared before returning.
unsafe impl Send for WordMeta {}

/// Read access to posting lists, shared by the growing representative table and the static
/// per-window / per-block indexes.
pub trait Index: Sync {
    fn prefetch_head(&self, w: usize);
    /// handle of the posting list of word `w`, u64::MAX if empty
    fn head(&self, w: usize) -> u64;
    fn prefetch_body(&self, h: u64);
    /// visit packed posting slices (`(rep & REP_MASK) | (cnt.min(255) << 24)`) in insertion order
    fn chain<F: FnMut(&[u32]) -> bool>(&self, h: u64, f: F);
    /// exact count for a posting whose packed count byte equals `CNT_OVERFLOW`
    fn big_count(&self, w: u32, rep: u32) -> u32;
    /// resolve frozen slice + chained head + length estimate in one lookup (None if empty)
    fn word_meta(&self, w: usize) -> Option<WordMeta>;
    /// prefetch the first cache lines of a resolved `WordMeta`
    fn prefetch_meta(&self, m: WordMeta);
    /// visit only the chained (unfrozen) blocks starting at `head`
    fn chain_blocks<F: FnMut(&[u32]) -> bool>(&self, head: u32, f: F);
}

impl Index for WordTable {
    #[inline(always)]
    fn prefetch_head(&self, w: usize) {
        prefetch(self.head_addr(w));
        if self.has_frozen {
            let a = self.arena_of(w);
            let ar = unsafe { self.arenas.get_unchecked(a) };
            if !ar.foff.is_empty() {
                prefetch(unsafe { ar.foff.as_ptr().add(w - ar.lo) });
            }
        }
    }
    #[inline(always)]
    fn head(&self, w: usize) -> u64 {
        let v = self.ht.get(w);
        let h = if v == EMPTY {
            NIL
        } else {
            let cnt = (v >> HT_CNT_SHIFT) as u32;
            if cnt == 1 {
                INLINE_TAG
            } else {
                let a = self.arena_of(w);
                ((a as u32) << OFF_BITS) | (((v >> HT_HEAD_SHIFT) & HT_OFF_MASK) as u32)
            }
        };
        if !self.has_frozen {
            return if h == NIL { u64::MAX } else { (w as u64) | ((h as u64) << 32) };
        }
        let (_, s, e) = self.frozen_run(w);
        if h == NIL && s == e {
            return u64::MAX;
        }
        (w as u64) | ((h as u64) << 32)
    }
    #[inline(always)]
    fn prefetch_body(&self, h: u64) {
        let fh = (h >> 32) as u32;
        if self.has_frozen {
            let w = (h & 0xffff_ffff) as usize;
            let (a, s, e) = self.frozen_run(w);
            if s < e {
                let ar = unsafe { self.arenas.get_unchecked(a) };
                prefetch(unsafe { ar.fdata.as_ptr().add(s) });
            }
        }
        if fh != NIL && fh != INLINE_TAG {
            prefetch(self.block_addr(fh));
        }
    }
    #[inline(always)]
    fn chain<F: FnMut(&[u32]) -> bool>(&self, h: u64, mut f: F) {
        let fh = (h >> 32) as u32;
        let w = (h & 0xffff_ffff) as usize;
        if self.has_frozen {
            let (a, s, e) = self.frozen_run(w);
            if s < e {
                let ar = unsafe { self.arenas.get_unchecked(a) };
                if !f(&ar.fdata.as_slice()[s..e]) {
                    return;
                }
            }
        }
        if fh == INLINE_TAG {
            let p = self.ht.get(w) as u32;
            let _ = f(&[p]);
        } else if fh != NIL {
            WordTable::chain(self, fh, f);
        }
    }
    #[inline]
    fn big_count(&self, w: u32, rep: u32) -> u32 {
        let a = self.arena_of(w as usize);
        let ar = unsafe { self.arenas.get_unchecked(a) };
        ar.big.get(&(w, rep)).copied().unwrap_or(CNT_OVERFLOW)
    }
    #[inline(always)]
    fn word_meta(&self, w: usize) -> Option<WordMeta> {
        let v = self.ht.get(w);
        let a = if self.has_frozen || (v >> HT_CNT_SHIFT) >= 2 { self.arena_of(w) } else { 0 };
        let (head, inline_p, chain_len) = if v == EMPTY {
            (NIL, 0u32, 0u32)
        } else {
            let cnt = (v >> HT_CNT_SHIFT) as u32;
            if cnt == 1 {
                (INLINE_TAG, v as u32, 1u32)
            } else {
                let head_off = ((v >> HT_HEAD_SHIFT) & HT_OFF_MASK) as u32;
                (((a as u32) << OFF_BITS) | head_off, 0u32, cnt)
            }
        };
        let (fptr, flen) = if self.has_frozen {
            let ar = unsafe { self.arenas.get_unchecked(a) };
            if ar.foff.is_empty() {
                (std::ptr::null(), 0u32)
            } else {
                let i = w - ar.lo;
                let foff = ar.foff.as_slice();
                let s = unsafe { *foff.get_unchecked(i) } as usize;
                let e = unsafe { *foff.get_unchecked(i + 1) } as usize;
                if s < e {
                    (unsafe { ar.fdata.as_ptr().add(s) }, (e - s) as u32)
                } else {
                    (std::ptr::null(), 0u32)
                }
            }
        } else {
            (std::ptr::null(), 0u32)
        };
        if head == NIL && flen == 0 {
            return None;
        }
        Some(WordMeta { fptr, flen, head, inline_p, est_len: flen.saturating_add(chain_len) })
    }
    #[inline(always)]
    fn prefetch_meta(&self, m: WordMeta) {
        if m.flen > 0 {
            prefetch(m.fptr);
        }
        if m.head != NIL && m.head != INLINE_TAG {
            prefetch(self.block_addr(m.head));
        }
    }
    #[inline(always)]
    fn chain_blocks<F: FnMut(&[u32]) -> bool>(&self, head: u32, f: F) {
        if head != NIL && head != INLINE_TAG {
            WordTable::chain(self, head, f);
        }
    }
}

/// Compact L2/L3-resident CSR inverted index for a small window subset (`U` or `R_win`),
/// using a split open-addressing table (`slot_word` + `slot_span`) cleared in O(distinct words).
#[derive(Clone, Copy)]
#[repr(C)]
struct MiniSlot {
    word: u32,
    off: u32,
    len: u32,
    cur: u32,
}

impl Default for MiniSlot {
    #[inline(always)]
    fn default() -> Self {
        MiniSlot { word: u32::MAX, off: 0, len: 0, cur: 0 }
    }
}

#[derive(Default)]
pub struct MiniIndex {
    slots: Vec<MiniSlot>,
    used: Vec<u32>,
    data: Vec<u32>,
    tmp_slots: Vec<u32>,
    tmp_postings: Vec<u32>,
    big: HashMap<(u32, u32), u32>,
    cur_cap: usize,
    mask: usize,
    shift: u32,
}

impl MiniIndex {
    #[inline(always)]
    fn hash(&self, w: u32) -> usize {
        ((w.wrapping_mul(0x9e37_79b1)) >> self.shift) as usize & self.mask
    }

    pub fn clear(&mut self) {
        let sp = self.slots.as_mut_ptr();
        for &h in &self.used {
            unsafe { (*sp.add(h as usize)).word = u32::MAX };
        }
        self.used.clear();
        self.data.clear();
        self.big.clear();
        self.cur_cap = 0;
        self.mask = 0;
        self.shift = 0;
    }

    pub fn shrink_oversized(&mut self) {
        if self.slots.capacity() > 524_288 {
            *self = MiniIndex::default();
        }
    }

    /// Build CSR index for `subset` of `batch`, assigning local rep ids `0..subset.len()`.
    pub fn build_subset(&mut self, naan: usize, batch: &WordBatch, subset: &[usize]) {
        self.clear();
        if subset.is_empty() {
            return;
        }
        let mut upper_words = 0usize;
        for &bi in subset {
            upper_words += batch.get(bi).codes.len();
        }
        if upper_words == 0 {
            return;
        }
        let est_distinct = upper_words.min(naan.max(1));
        let cur_cap = (est_distinct.saturating_mul(2) + 1).next_power_of_two().clamp(1024, 1 << 25);
        if self.slots.len() < cur_cap {
            self.slots.resize(cur_cap, MiniSlot::default());
        }
        let bits = cur_cap.trailing_zeros();
        self.cur_cap = cur_cap;
        self.mask = cur_cap - 1;
        self.shift = 32 - bits;
        self.tmp_slots.clear();
        self.tmp_postings.clear();

        let sp = self.slots.as_mut_ptr();
        let mask = self.mask;
        let shift = self.shift;

        for (r, &bi) in subset.iter().enumerate() {
            let wl = batch.get(bi);
            let rep = r as u32;
            for (&cn, &w) in wl.counts.iter().zip(wl.codes.iter()) {
                if cn == 0 || w < 0 {
                    continue;
                }
                let wu = w as u32;
                let mut h = ((wu.wrapping_mul(0x9e37_79b1)) >> shift) as usize & mask;
                loop {
                    let s = unsafe { &mut *sp.add(h) };
                    if s.word == wu {
                        s.len += 1;
                        break;
                    }
                    if s.word == u32::MAX {
                        s.word = wu;
                        s.len = 1;
                        self.used.push(h as u32);
                        break;
                    }
                    h = (h + 1) & mask;
                }
                if cn >= CNT_OVERFLOW {
                    self.big.insert((wu, rep), cn);
                }
                self.tmp_slots.push(h as u32);
                self.tmp_postings.push(pack_posting(rep, cn));
            }
        }

        let mut off = 0u32;
        for &h in &self.used {
            let s = unsafe { &mut *sp.add(h as usize) };
            s.off = off;
            s.cur = off;
            off += s.len;
        }
        self.data.resize(off as usize, 0);
        let dptr = self.data.as_mut_ptr();
        for (&h, &p) in self.tmp_slots.iter().zip(self.tmp_postings.iter()) {
            let s = unsafe { &mut *sp.add(h as usize) };
            let pos = s.cur as usize;
            s.cur += 1;
            unsafe { *dptr.add(pos) = p };
        }
    }

    #[inline(always)]
    fn find_slot(&self, w: u32) -> Option<MiniSlot> {
        if self.cur_cap == 0 {
            return None;
        }
        let sp = self.slots.as_ptr();
        let mask = self.mask;
        let mut h = self.hash(w);
        loop {
            let s = unsafe { *sp.add(h) };
            if s.word == w {
                return Some(s);
            }
            if s.word == u32::MAX {
                return None;
            }
            h = (h + 1) & mask;
        }
    }
}

impl Index for MiniIndex {
    #[inline(always)]
    fn prefetch_head(&self, w: usize) {
        if self.cur_cap != 0 {
            prefetch(unsafe { self.slots.as_ptr().add(self.hash(w as u32)) });
        }
    }
    #[inline(always)]
    fn head(&self, w: usize) -> u64 {
        match self.find_slot(w as u32) {
            Some(s) => (s.off as u64) | ((s.len as u64) << 32),
            None => u64::MAX,
        }
    }
    #[inline(always)]
    fn prefetch_body(&self, h: u64) {
        if h != u64::MAX {
            let start = h as u32 as usize;
            prefetch(unsafe { self.data.as_ptr().add(start) });
        }
    }
    #[inline(always)]
    fn chain<F: FnMut(&[u32]) -> bool>(&self, h: u64, mut f: F) {
        if h != u64::MAX {
            let start = h as u32 as usize;
            let len = (h >> 32) as usize;
            let _ = f(&self.data[start..start + len]);
        }
    }
    #[inline]
    fn big_count(&self, w: u32, rep: u32) -> u32 {
        self.big.get(&(w, rep)).copied().unwrap_or(CNT_OVERFLOW)
    }
    #[inline(always)]
    fn word_meta(&self, w: usize) -> Option<WordMeta> {
        let s = self.find_slot(w as u32)?;
        Some(WordMeta {
            fptr: unsafe { self.data.as_ptr().add(s.off as usize) },
            flen: s.len,
            head: u32::MAX,
            inline_p: 0,
            est_len: s.len,
        })
    }
    #[inline(always)]
    fn prefetch_meta(&self, m: WordMeta) {
        if m.flen > 0 {
            prefetch(m.fptr);
        }
    }
    #[inline(always)]
    fn chain_blocks<F: FnMut(&[u32]) -> bool>(&self, _head: u32, _f: F) {}
}

/// Reverse-complement word index (make_comp_short_word_index).
pub fn comp_word(code: i32, naa: usize) -> i32 {
    let mut k = code;
    let mut digits = [0i32; 16];
    for d in digits.iter_mut().take(naa) {
        *d = k % 4;
        k /= 4;
    }
    let mut icomp = 0i32;
    let mut p = 1i32;
    for kk in 0..naa {
        icomp += (3 - digits[naa - 1 - kk]) * p;
        p *= 4;
    }
    icomp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_postings_and_big_count_survive_freeze_remap() {
        let mut wt = WordTable::new(4096);
        let wl0 = WordList { codes: vec![7, 7, 13], counts: vec![300, 0, 2], skip: 0 };
        let wl1 = WordList { codes: vec![7, 13], counts: vec![254, 400], skip: 0 };
        let wl2 = WordList { codes: vec![7], counts: vec![512], skip: 0 };
        wt.add(0, &wl0);
        wt.add(1, &wl1);
        wt.add(2, &wl2);
        assert_eq!(wt.size, 5);
        assert_eq!(wt.big_count(7, 0), 300);
        assert_eq!(wt.big_count(13, 1), 400);
        assert_eq!(wt.big_count(7, 2), 512);

        // Drop rep 1, renumber rep 0 -> 0 and rep 2 -> 1.
        wt.compact(&[0, u32::MAX, 1], 2);
        assert_eq!(wt.size, 3);
        assert_eq!(wt.fresh_words(), 0);

        let mut got7 = Vec::new();
        let h7 = Index::head(&wt, 7);
        assert_ne!(h7, u64::MAX);
        Index::chain(&wt, h7, |seg| {
            for &p in seg {
                let r = p & REP_MASK;
                let raw = p >> CNT_SHIFT;
                let c = if raw < CNT_OVERFLOW { raw } else { wt.big_count(7, r) };
                got7.push((r, c));
            }
            true
        });
        assert_eq!(got7, vec![(0, 300), (1, 512)]);

        let mut got13 = Vec::new();
        let h13 = Index::head(&wt, 13);
        Index::chain(&wt, h13, |seg| {
            for &p in seg {
                got13.push((p & REP_MASK, p >> CNT_SHIFT));
            }
            true
        });
        assert_eq!(got13, vec![(0, 2)]);

        // Second compaction dropping already-frozen rep 0 exercises frozen_id == false remap.
        wt.compact(&[u32::MAX, 0], 2);
        assert_eq!(wt.size, 1);
        assert_eq!(wt.big_count(7, 0), 512);
        let mut got7_after = Vec::new();
        let h7_after = Index::head(&wt, 7);
        Index::chain(&wt, h7_after, |seg| {
            for &p in seg {
                let r = p & REP_MASK;
                let raw = p >> CNT_SHIFT;
                let c = if raw < CNT_OVERFLOW { raw } else { wt.big_count(7, r) };
                got7_after.push((r, c));
            }
            true
        });
        assert_eq!(got7_after, vec![(0, 512)]);
        assert_eq!(Index::head(&wt, 13), u64::MAX);
    }

    #[test]
    fn exact_fresh_len_and_parallel_add_batch() {
        crate::par::init(4);
        let mut wt = WordTable::new(4096);
        let mut offs = vec![0usize];
        let mut codes = Vec::new();
        let mut counts = Vec::new();
        let mut skips = Vec::new();
        // 50 reps: word 10 appears in all 50, word 20 in 1 (inline), word 3000 in 12
        for r in 0..50usize {
            codes.push(10);
            counts.push(1);
            if r == 0 {
                codes.push(20);
                counts.push(2);
            }
            if r < 12 {
                codes.push(3000);
                counts.push(1);
            }
            offs.push(codes.len());
            skips.push(0);
        }
        let batch = WordBatch { offs, codes, counts, skips };
        wt.add_batch(0, &batch, 4);
        assert_eq!(wt.word_meta(10).unwrap().est_len, 50);
        assert_eq!(wt.word_meta(20).unwrap().est_len, 1);
        assert_eq!(wt.word_meta(3000).unwrap().est_len, 12);
        assert!(wt.word_meta(99).is_none());

        // Freeze half as live, add 3 more fresh -> est_len == flen + fresh_len
        let remap: Vec<u32> = (0..50u32).map(|r| if r % 2 == 0 { r / 2 } else { u32::MAX }).collect();
        wt.compact(&remap, 4);
        assert_eq!(wt.word_meta(10).unwrap().est_len, 25);
        assert_eq!(wt.word_meta(20).unwrap().est_len, 1);
        assert_eq!(wt.word_meta(3000).unwrap().est_len, 6);

        let extra = WordList { codes: vec![10, 3000], counts: vec![1, 1], skip: 0 };
        wt.add(25, &extra);
        wt.add(26, &extra);
        wt.add(27, &extra);
        assert_eq!(wt.word_meta(10).unwrap().est_len, 28);
        assert_eq!(wt.word_meta(3000).unwrap().est_len, 9);
    }

    #[test]
    fn mmap_u32_grows_and_releases() {
        let mut m = MmapU32::default();
        assert!(m.is_empty());
        m.extend_zeroed(100);
        for (i, x) in m.as_mut_slice().iter_mut().enumerate() {
            *x = i as u32 * 3;
        }
        m.extend_zeroed(20_000);
        assert_eq!(m.len(), 20_000);
        for i in 0..100 {
            assert_eq!(m.as_slice()[i], i as u32 * 3);
        }
        assert_eq!(m.as_slice()[19_999], 0);
        m.release();
        assert!(m.is_empty());
    }

    #[test]
    fn single_pass_freeze_none_and_mini_index_match() {
        crate::par::init(4);
        let mut wt = WordTable::new(4096);
        let mut offs = vec![0usize];
        let mut codes = Vec::new();
        let mut counts = Vec::new();
        let mut skips = Vec::new();
        for r in 0..40usize {
            codes.push(7);
            counts.push(if r == 3 { 310 } else { 1 });
            codes.push((20 + r % 15) as i32);
            counts.push(2);
            if r % 4 == 0 {
                codes.push(3000);
                counts.push(1);
            }
            offs.push(codes.len());
            skips.push(0);
        }
        let batch = WordBatch { offs, codes, counts, skips };
        let first_half: Vec<usize> = (0..20).collect();
        let second_half: Vec<usize> = (20..40).collect();
        wt.add_batch_subset(0, &batch, &first_half, 4);
        wt.freeze(None, 4);
        assert_eq!(wt.fresh_size(), 0);
        wt.add_batch_subset(20, &batch, &second_half, 4);
        wt.freeze(None, 4);
        assert_eq!(wt.fresh_size(), 0);
        assert_eq!(wt.big_count(7, 3), 310);

        let all_sub: Vec<usize> = (0..40).collect();
        let mut mini = MiniIndex::default();
        mini.build_subset(4096, &batch, &all_sub);
        assert_eq!(mini.big_count(7, 3), 310);

        for w in [7usize, 20, 25, 34, 3000, 999] {
            let mut a = Vec::new();
            let ha = Index::head(&wt, w);
            if ha != u64::MAX {
                Index::chain(&wt, ha, |seg| {
                    a.extend_from_slice(seg);
                    true
                });
            }
            let mut b = Vec::new();
            let hb = Index::head(&mini, w);
            if hb != u64::MAX {
                Index::chain(&mini, hb, |seg| {
                    b.extend_from_slice(seg);
                    true
                });
            }
            assert_eq!(a, b, "word {w} postings mismatch");
            let ma = wt.word_meta(w).map(|m| m.est_len);
            let mb = mini.word_meta(w).map(|m| m.est_len);
            assert_eq!(ma, mb, "word {w} meta mismatch");
        }

        // Verify MiniIndex reuse on smaller subset clears prior words cleanly.
        mini.build_subset(4096, &batch, &[0, 5]);
        assert_eq!(mini.word_meta(7).unwrap().est_len, 2);
        assert!(mini.word_meta(34).is_none());
    }
}
