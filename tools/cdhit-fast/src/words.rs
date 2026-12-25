//! Short-word (k-mer) encoding and the append-only inverted word table of representatives.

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

    /// EncodeWords / calc_ann_list.
    pub fn encode(&mut self, s: &[u8], out: &mut WordList) {
        let naa = self.naa;
        let len = s.len();
        out.codes.clear();
        out.counts.clear();
        out.skip = 0;
        if len < naa {
            return;
        }
        let aan_no = len - naa + 1;
        out.codes.reserve(aan_no);
        // rolling encode
        let base = if self.est { 4i64 } else { 21i64 };
        let top = self.pow[naa - 1];
        let mut code: i64 = 0;
        for &c in &s[..naa - 1] {
            code = code * base + c as i64;
        }
        for j in 0..aan_no {
            code = code * base + s[j + naa - 1] as i64;
            out.codes.push(code as i32);
            code -= s[j] as i64 * top;
        }
        if self.est {
            // words containing a base >= 4 become -1
            let mut last_bad: isize = -1_000_000;
            for (j, &ch) in s.iter().enumerate().take(len) {
                if ch >= 4 {
                    last_bad = j as isize;
                }
                if j + 1 >= naa {
                    let w = j + 1 - naa;
                    if last_bad >= w as isize {
                        out.codes[w] = -1;
                    }
                }
            }
            out.skip = out.codes.iter().filter(|&&c| c == -1).count() as i32;
        }
        self.sort_codes(&mut out.codes);
        out.counts.resize(aan_no, 1);
        for j in (1..aan_no).rev() {
            if out.codes[j] == out.codes[j - 1] {
                out.counts[j - 1] += out.counts[j];
                out.counts[j] = 0;
            }
        }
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

pub const NARENA: usize = 64;
const OFF_BITS: u32 = 26;
const OFF_MASK: u32 = (1 << OFF_BITS) - 1;

/// Posting blocks of one word range: [next, len | cap<<16, (rep,cnt)*], 8-u32 aligned.
#[derive(Default)]
pub struct Arena {
    data: Vec<u32>,
    touched: Vec<u32>,
    /// frozen CSR part: word range [lo, hi), offsets (pairs) and [rep, cnt] data
    lo: usize,
    hi: usize,
    foff: Vec<u32>,
    fdata: Vec<u32>,
}

/// Append-only inverted index word -> [(rep, count)] keeping insertion order per word.
/// The word space is split into `NARENA` contiguous ranges, each with its own block arena,
/// so bulk insertion runs in parallel without locks. `ht[w]` = head << 32 | tail, where a
/// block reference is arena << 26 | (offset / 8).
pub struct WordTable {
    ht: HugeArr,
    arenas: Vec<Arena>,
    naan: usize,
    /// Fixed-point multiplier for division-free `arena_of(w)`: `floor(w * recip / 2^64)`.
    recip: u64,
    has_frozen: bool,
    fresh: usize,
    /// total number of (word, rep) entries, CD-HIT's `WordTable::size`
    pub size: usize,
}

const EMPTY: u64 = u64::MAX;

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
        let t = WordTable { ht: HugeArr::new(naan, EMPTY), arenas, naan, recip, has_frozen: false, size: 0, fresh: 0 };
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

    /// Move all chained postings into the contiguous per-arena CSR, optionally dropping /
    /// renumbering local ids through `remap` (u32::MAX = drop).
    pub fn freeze(&mut self, remap: Option<&[u32]>, threads: usize) {
        let ht = SendPtr(&self.ht as *const HugeArr as *mut HugeArr);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let arenas = SendPtr(self.arenas.as_mut_ptr());
        let kept = std::sync::atomic::AtomicUsize::new(0);
        crate::par::par_threads(threads.clamp(1, NARENA), &|_tid: usize| loop {
            let a = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if a >= NARENA {
                break;
            }
            let ar = unsafe { &mut *arenas.get().add(a) };
            let htm = unsafe { &mut *ht.get() };
            if ar.touched.is_empty() && remap.is_none() {
                kept.fetch_add(ar.fdata.len() / 2, std::sync::atomic::Ordering::Relaxed);
                continue;
            }
            let range = ar.hi - ar.lo;
            let has_frozen = !ar.foff.is_empty();
            let mut nfoff: Vec<u32> = Vec::with_capacity(range + 1);
            let mut nfdata: Vec<u32> = Vec::with_capacity(ar.fdata.len() + ar.data.len());
            nfoff.push(0);
            for w in ar.lo..ar.hi {
                if has_frozen {
                    let s = ar.foff[w - ar.lo] as usize;
                    let e = ar.foff[w - ar.lo + 1] as usize;
                    for k in s..e {
                        let r = ar.fdata[2 * k];
                        let r2 = match remap {
                            Some(m) => m[r as usize],
                            None => r,
                        };
                        if r2 != u32::MAX {
                            nfdata.push(r2);
                            nfdata.push(ar.fdata[2 * k + 1]);
                        }
                    }
                }
                let v = htm.get(w);
                if v != EMPTY {
                    let mut b = (v >> 32) as u32;
                    while b != NIL {
                        let off = (b & OFF_MASK) as usize * 8;
                        let len = (ar.data[off + 1] & 0xffff) as usize;
                        for k in 0..len {
                            let r = ar.data[off + 2 + 2 * k];
                            let r2 = match remap {
                                Some(m) => m[r as usize],
                                None => r,
                            };
                            if r2 != u32::MAX {
                                nfdata.push(r2);
                                nfdata.push(ar.data[off + 3 + 2 * k]);
                            }
                        }
                        b = ar.data[off];
                    }
                    htm.set(w, EMPTY);
                }
                nfoff.push((nfdata.len() / 2) as u32);
            }
            kept.fetch_add(nfdata.len() / 2, std::sync::atomic::Ordering::Relaxed);
            ar.foff = nfoff;
            ar.fdata = nfdata;
            ar.data.clear();
            ar.touched.clear();
        });
        self.size = kept.into_inner();
        self.has_frozen = self.arenas.iter().any(|ar| !ar.foff.is_empty());
        self.fresh = 0;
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
                ar.touched.clear();
                ar.data.clear();
                ar.foff.clear();
                ar.fdata.clear();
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
                ar.touched.clear();
                ar.data.clear();
                ar.foff.clear();
                ar.fdata.clear();
            });
        }
        self.size = 0;
        self.has_frozen = false;
        self.fresh = 0;
    }

    #[inline(always)]
    fn bref(a: usize, off: usize) -> u32 {
        debug_assert!(off.is_multiple_of(8) && (off / 8) as u32 <= OFF_MASK);
        ((a as u32) << OFF_BITS) | (off / 8) as u32
    }

    #[inline]
    fn push_into(ht: &HugeArr, ar: &mut Arena, a: usize, w: usize, rep: u32, cnt: u32) {
        let ht = ht as *const HugeArr as *mut HugeArr;
        let cur = unsafe { (*ht).get(w) };
        let data = &mut ar.data;
        if cur == EMPTY {
            let off = data.len();
            data.resize(off + 16, 0);
            data[off] = NIL;
            data[off + 1] = 1 | (7 << 16);
            data[off + 2] = rep;
            data[off + 3] = cnt;
            let r = Self::bref(a, off) as u64;
            unsafe { (*ht).set(w, (r << 32) | r) };
            ar.touched.push(w as u32);
            return;
        }
        let t = ((cur & 0xffff_ffff) as u32 & OFF_MASK) as usize * 8;
        let lc = data[t + 1];
        let (len, cap) = (lc & 0xffff, lc >> 16);
        if len < cap {
            data[t + 2 + 2 * len as usize] = rep;
            data[t + 3 + 2 * len as usize] = cnt;
            data[t + 1] = (len + 1) | (cap << 16);
            return;
        }
        let ncap = ((cap + 1) * 2 - 1).min(4095);
        let words = (2 + 2 * ncap as usize + 7) & !7;
        let off = data.len();
        data.resize(off + words, 0);
        data[off] = NIL;
        data[off + 1] = 1 | (ncap << 16);
        data[off + 2] = rep;
        data[off + 3] = cnt;
        let r = Self::bref(a, off);
        data[t] = r;
        unsafe { (*ht).set(w, (cur & 0xffff_ffff_0000_0000) | r as u64) };
    }

    /// AddWordCounts for one representative (sequential path).
    pub fn add(&mut self, rep: u32, wl: &WordList) {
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

    /// Insert many representatives (`reps[k]` gets local id `first + k`) in parallel.
    pub fn add_many(&mut self, first: u32, reps: &[&WordList], threads: usize) {
        if reps.is_empty() {
            return;
        }
        let threads = threads.max(1);
        if threads == 1 || reps.len() < 8 {
            for (k, wl) in reps.iter().enumerate() {
                self.add(first + k as u32, wl);
            }
            return;
        }
        // 1. scatter (word, rep, cnt) by arena, per chunk of reps (keeps rep order)
        let nchunk = threads.min(reps.len());
        let per = reps.len().div_ceil(nchunk);
        let me = &*self;
        type BucketList = Vec<Vec<(u32, u32, u32)>>;
        let mut slots: Vec<BucketList> = (0..nchunk).map(|_| Vec::new()).collect();
        let slotsp = SendPtr(slots.as_mut_ptr());
        crate::par::par_threads(nchunk, &|c: usize| {
            let mut b: BucketList = (0..NARENA).map(|_| Vec::new()).collect();
            let lo = c * per;
            let hi = ((c + 1) * per).min(reps.len());
            for (k, wl) in reps.iter().enumerate().take(hi).skip(lo) {
                for (j, &cn) in wl.counts.iter().enumerate() {
                    let w = wl.codes[j];
                    if cn != 0 && w >= 0 {
                        b[me.arena_of(w as usize)].push((w as u32, first + k as u32, cn));
                    }
                }
            }
            unsafe { *slotsp.get().add(c) = b };
        });
        let buckets = slots;
        let total: usize = buckets.iter().map(|b| b.iter().map(|v| v.len()).sum::<usize>()).sum();
        // 2. each arena inserted by one thread
        let next = std::sync::atomic::AtomicUsize::new(0);
        let arenas = SendPtr(self.arenas.as_mut_ptr());
        let ht = &self.ht;
        let buckets = &buckets;
        crate::par::par_threads(threads.min(NARENA), &|_tid: usize| loop {
            let a = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if a >= NARENA {
                break;
            }
            let ar = unsafe { &mut *arenas.get().add(a) };
            for b in buckets.iter() {
                let v = &b[a];
                for (k, &(w, r, c)) in v.iter().enumerate() {
                    if k + 8 < v.len() {
                        prefetch(ht.addr(v[k + 8].0 as usize));
                    }
                    WordTable::push_into(ht, ar, a, w as usize, r, c);
                }
            }
        });
        self.size += total;
        self.fresh += total;
    }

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
        (a, ar.foff[i] as usize, ar.foff[i + 1] as usize)
    }

    #[inline(always)]
    pub fn head(&self, w: usize) -> u32 {
        let v = self.ht.get(w);
        if v == EMPTY { NIL } else { (v >> 32) as u32 }
    }

    #[inline(always)]
    pub fn head_addr(&self, w: usize) -> *const u64 {
        self.ht.addr(w)
    }

    #[inline(always)]
    pub fn block_addr(&self, b: u32) -> *const u32 {
        let a = (b >> OFF_BITS) as usize;
        unsafe { self.arenas.get_unchecked(a).data.as_ptr().add((b & OFF_MASK) as usize * 8) }
    }

    /// Visit the postings of block chain starting at `b`.
    #[inline(always)]
    pub fn chain(&self, mut b: u32, mut f: impl FnMut(&[u32]) -> bool) {
        while b != NIL {
            let p = self.block_addr(b);
            let len = unsafe { *p.add(1) & 0xffff } as usize;
            let seg = unsafe { std::slice::from_raw_parts(p.add(2), 2 * len) };
            if !f(seg) {
                return;
            }
            b = unsafe { *p };
        }
    }
}

/// Read access to posting lists, shared by the growing representative table and the static
/// per-window / per-block indexes.
pub trait Index: Sync {
    fn prefetch_head(&self, w: usize);
    /// handle of the posting list of word `w`, u64::MAX if empty
    fn head(&self, w: usize) -> u64;
    fn prefetch_body(&self, h: u64);
    /// visit posting slices ([rep, cnt]*) in insertion order until `f` returns false
    fn chain<F: FnMut(&[u32]) -> bool>(&self, h: u64, f: F);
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
        let h = WordTable::head(self, w);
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
                prefetch(unsafe { ar.fdata.as_ptr().add(2 * s) });
            }
        }
        if fh != NIL {
            prefetch(self.block_addr(fh));
        }
    }
    #[inline(always)]
    fn chain<F: FnMut(&[u32]) -> bool>(&self, h: u64, mut f: F) {
        let fh = (h >> 32) as u32;
        if self.has_frozen {
            let w = (h & 0xffff_ffff) as usize;
            let (a, s, e) = self.frozen_run(w);
            if s < e {
                let ar = unsafe { self.arenas.get_unchecked(a) };
                if !f(&ar.fdata[2 * s..2 * e]) {
                    return;
                }
            }
        }
        if fh != NIL {
            WordTable::chain(self, fh, f);
        }
    }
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
