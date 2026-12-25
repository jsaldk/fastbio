//! FM-index over the native BWA `.bwt` / `.sa` files.
//!
//! `.bwt` layout (0.7.x): primary(u64), L2[1..5](u64 x4), then blocks of
//! 16 u32: 4 u64 occurrence counts followed by 128 2-bit bases (MSB first).
//! The block array and `.sa` are read into 64-byte aligned, transparent-
//! hugepage anonymous mappings, so every occurrence block is one cache line
//! and random FM-index / SA accesses rarely miss the TLB.

use std::fs::File;
use std::io::{self, Read};

pub const OCC_INTV_SHIFT: u32 = 7;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Intv {
    pub x: [u64; 3],
    pub info: u64,
}

/// Zero-initialised u32 buffer in anonymous memory, 2 MiB aligned and
/// advised for transparent huge pages (the FM-index is accessed randomly, so
/// TLB reach matters as much as cache misses).
pub struct AlignedU32 {
    ptr: *mut u32,
    len: usize,
    map_len: usize,
}
unsafe impl Send for AlignedU32 {}
unsafe impl Sync for AlignedU32 {}

pub fn huge_alloc(bytes: usize) -> (*mut u8, usize) {
    const HP: usize = 2 << 20;
    let body = bytes.max(1).div_ceil(HP) * HP;
    let map_len = body + HP;
    let p = unsafe {
        libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
    };
    assert!(p != libc::MAP_FAILED, "out of memory allocating {} bytes", bytes);
    let base = p as usize;
    let a = base.div_ceil(HP) * HP;
    let lead = a - base;
    if lead > 0 {
        unsafe { libc::munmap(p, lead) };
    }
    let len = map_len - lead;
    unsafe { libc::madvise(a as *mut libc::c_void, len, libc::MADV_HUGEPAGE) };
    (a as *mut u8, len)
}

pub fn huge_free(p: *mut u8, map_len: usize) {
    unsafe { libc::munmap(p as *mut libc::c_void, map_len) };
}

impl AlignedU32 {
    pub fn new(len: usize) -> Self {
        let (p, map_len) = huge_alloc(len.max(1) * 4);
        AlignedU32 { ptr: p as *mut u32, len, map_len }
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[u32] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn as_ptr(&self) -> *const u32 {
        self.ptr
    }
}
impl Drop for AlignedU32 {
    fn drop(&mut self) {
        huge_free(self.ptr as *mut u8, self.map_len);
    }
}

pub struct Bwt {
    pub primary: u64,
    pub l2: [u64; 5],
    pub seq_len: u64,
    pub bwt: AlignedU32,
    pub sa_intv: u64,
    pub n_sa: u64,
    sa_buf: Option<AlignedU32>,
    sa_ptr: *const u64, // points at sa[1] in the file (sa[0] == -1 implicitly)
}
unsafe impl Send for Bwt {}
unsafe impl Sync for Bwt {}

const LO: u64 = 0x5555_5555_5555_5555;

#[inline(always)]
fn word64(w: &[u32], q: usize) -> u64 {
    ((w[2 * q] as u64) << 32) | w[2 * q + 1] as u64
}

/// Read two adjacent u32 words as one u64 without byte/word reordering.
/// Valid for full-word popcounts where base position order does not matter.
#[inline(always)]
fn word64_full(w: &[u32], q: usize) -> u64 {
    unsafe { std::ptr::read_unaligned(w.as_ptr().add(2 * q) as *const u64) }
}

impl Bwt {
    pub fn restore(prefix: &str) -> io::Result<Bwt> {
        let fn_bwt = format!("{}.bwt", prefix);
        let mut f = File::open(&fn_bwt)?;
        let flen = f.metadata()?.len();
        let bwt_size = (flen - 8 * 5) >> 2;
        let mut hdr = [0u8; 40];
        f.read_exact(&mut hdr)?;
        let rd = |i: usize| u64::from_le_bytes(hdr[i * 8..i * 8 + 8].try_into().unwrap());
        let primary = rd(0);
        let l2 = [0, rd(1), rd(2), rd(3), rd(4)];
        let mut bwt = AlignedU32::new(bwt_size as usize + 16);
        {
            let buf = bwt.as_mut_slice();
            let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, bwt_size as usize * 4) };
            let mut off = 0;
            while off < bytes.len() {
                let n = f.read(&mut bytes[off..])?;
                if n == 0 {
                    break;
                }
                off += n;
            }
        }
        let seq_len = l2[4];
        let mut b = Bwt {
            primary,
            l2,
            seq_len,
            bwt,
            sa_intv: 0,
            n_sa: 0,
            sa_buf: None,
            sa_ptr: std::ptr::null(),
        };
        // .sa: header (7 x u64) then sa[1..n_sa]
        let fn_sa = format!("{}.sa", prefix);
        let mut f = File::open(&fn_sa)?;
        let mut hdr = [0u8; 56];
        f.read_exact(&mut hdr)?;
        let r = |i: usize| u64::from_le_bytes(hdr[i * 8..i * 8 + 8].try_into().unwrap());
        if r(0) != b.primary {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "SA-BWT inconsistency: primary is not the same."));
        }
        b.sa_intv = r(5);
        if r(6) != b.seq_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "SA-BWT inconsistency: seq_len is not the same."));
        }
        b.n_sa = (b.seq_len + b.sa_intv) / b.sa_intv;
        let mut sa = AlignedU32::new(2 * (b.n_sa as usize - 1));
        {
            let buf = sa.as_mut_slice();
            let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, buf.len() * 4) };
            f.read_exact(bytes).map_err(|_| io::Error::new(io::ErrorKind::UnexpectedEof, "truncated .sa"))?;
        }
        b.sa_ptr = sa.as_ptr() as *const u64;
        b.sa_buf = Some(sa);
        Ok(b)
    }

    #[inline(always)]
    /// The packed BWT words (64-byte blocks: 4 x u64 counts + 128 2-bit bases).
    pub fn words(&self) -> &[u32] {
        self.bwt.as_slice()
    }

    /// sa[1 .. n_sa) as stored in the .sa file (sa[0] is -1 implicitly).
    pub fn sa_stored(&self) -> &[u64] {
        unsafe { std::slice::from_raw_parts(self.sa_ptr, self.n_sa as usize - 1) }
    }

    pub fn sa_at(&self, i: u64) -> u64 {
        if i == 0 {
            u64::MAX
        } else {
            unsafe { std::ptr::read_unaligned(self.sa_ptr.add(i as usize - 1)) }
        }
    }

    #[inline(always)]
    fn block(&self, k: u64) -> &[u32] {
        let s = ((k >> 7) << 4) as usize;
        unsafe { std::slice::from_raw_parts(self.bwt.as_ptr().add(s), 16) }
    }

    #[inline(always)]
    pub fn prefetch(&self, k: u64) {
        let k = k - (k >= self.primary && k != u64::MAX) as u64;
        let s = ((k >> 7) << 4) as usize;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            _mm_prefetch(self.bwt.as_ptr().add(s) as *const i8, _MM_HINT_T0);
        }
    }

    #[inline(always)]
    pub fn b0(&self, k: u64) -> u8 {
        let w = self.bwt.as_slice()[(((k >> 7) << 4) + 8 + ((k & 0x7f) >> 4)) as usize];
        ((w >> (((!k) & 15) << 1)) & 3) as u8
    }

    /// Counts of each base in bases `[m0, m1)` (0 <= m0 <= m1 <= 128) of block `w`.
    #[inline(always)]
    fn count4_range(w: &[u32], m0: u64, m1: u64, cnt: &mut [u64; 4]) {
        if m0 >= m1 {
            return;
        }
        let mut a = 0u32;
        let mut c = 0u32;
        let mut g = 0u32;
        let q0 = (m0 >> 5) as usize;
        let q1 = (m1 >> 5) as usize;
        let r0 = (m0 & 31) as u32;
        let r1 = (m1 & 31) as u32;
        if q0 == q1 {
            let x = word64(&w[8..], q0);
            let hi_mask = !0u64 << (64 - 2 * r1);
            let lo_mask = if r0 == 0 { !0u64 } else { !0u64 >> (2 * r0) };
            let mask = hi_mask & lo_mask;
            let lo = x & LO & mask;
            let hi = (x >> 1) & LO & mask;
            a += (!(hi | lo) & LO & mask).count_ones();
            c += (lo & !hi).count_ones();
            g += (hi & !lo).count_ones();
        } else {
            let mut q = q0;
            if r0 != 0 {
                let x = word64(&w[8..], q);
                let mask = !0u64 >> (2 * r0);
                let lo = x & LO & mask;
                let hi = (x >> 1) & LO & mask;
                a += (!(hi | lo) & LO & mask).count_ones();
                c += (lo & !hi).count_ones();
                g += (hi & !lo).count_ones();
                q += 1;
            }
            while q < q1 {
                let x = word64_full(&w[8..], q);
                let lo = x & LO;
                let hi = (x >> 1) & LO;
                a += (!(hi | lo) & LO).count_ones();
                c += (lo & !hi).count_ones();
                g += (hi & !lo).count_ones();
                q += 1;
            }
            if r1 != 0 {
                let x = word64(&w[8..], q1);
                let mask = !0u64 << (64 - 2 * r1);
                let lo = x & LO & mask;
                let hi = (x >> 1) & LO & mask;
                a += (!(hi | lo) & LO & mask).count_ones();
                c += (lo & !hi).count_ones();
                g += (hi & !lo).count_ones();
            }
        }
        let t = (m1 - m0) as u32 - a - c - g;
        cnt[0] += a as u64;
        cnt[1] += c as u64;
        cnt[2] += g as u64;
        cnt[3] += t as u64;
    }

    #[inline(always)]
    fn count4(w: &[u32], m: u64, cnt: &mut [u64; 4]) {
        let mut a = 0u32;
        let mut c = 0u32;
        let mut g = 0u32;
        let full = (m >> 5) as usize;
        for q in 0..full {
            let x = word64_full(&w[8..], q);
            let lo = x & LO;
            let hi = (x >> 1) & LO;
            a += (!(hi | lo) & LO).count_ones();
            c += (lo & !hi).count_ones();
            g += (hi & !lo).count_ones();
        }
        let r = (m & 31) as u32;
        if r != 0 {
            let x = word64(&w[8..], full);
            let mask = !0u64 << (64 - 2 * r);
            let lo = x & LO & mask;
            let hi = (x >> 1) & LO & mask;
            a += (!(hi | lo) & LO & mask).count_ones();
            c += (lo & !hi).count_ones();
            g += (hi & !lo).count_ones();
        }
        let t = m as u32 - a - c - g;
        cnt[0] += a as u64;
        cnt[1] += c as u64;
        cnt[2] += g as u64;
        cnt[3] += t as u64;
    }

    #[inline(always)]
    fn count1(w: &[u32], m: u64, ch: u8) -> u64 {
        let pat = [0u64, LO, LO << 1, !0u64][ch as usize];
        let mut n = 0u32;
        let full = (m >> 5) as usize;
        for q in 0..full {
            let y = word64_full(&w[8..], q) ^ pat;
            n += (!(y | (y >> 1)) & LO).count_ones();
        }
        let r = (m & 31) as u32;
        if r != 0 {
            let y = word64(&w[8..], full) ^ pat;
            let mask = !0u64 << (64 - 2 * r);
            n += (!(y | (y >> 1)) & LO & mask).count_ones();
        }
        n as u64
    }

    #[inline(always)]
    fn count1_range(w: &[u32], m0: u64, m1: u64, ch: u8) -> u64 {
        if m0 >= m1 {
            return 0;
        }
        let pat = [0u64, LO, LO << 1, !0u64][ch as usize];
        let q0 = (m0 >> 5) as usize;
        let q1 = (m1 >> 5) as usize;
        let r0 = (m0 & 31) as u32;
        let r1 = (m1 & 31) as u32;
        let mut n = 0u32;
        if q0 == q1 {
            let y = word64(&w[8..], q0) ^ pat;
            let hi_mask = !0u64 << (64 - 2 * r1);
            let lo_mask = if r0 == 0 { !0u64 } else { !0u64 >> (2 * r0) };
            n += (!(y | (y >> 1)) & LO & hi_mask & lo_mask).count_ones();
        } else {
            let mut q = q0;
            if r0 != 0 {
                let y = word64(&w[8..], q) ^ pat;
                let mask = !0u64 >> (2 * r0);
                n += (!(y | (y >> 1)) & LO & mask).count_ones();
                q += 1;
            }
            while q < q1 {
                let y = word64_full(&w[8..], q) ^ pat;
                n += (!(y | (y >> 1)) & LO).count_ones();
                q += 1;
            }
            if r1 != 0 {
                let y = word64(&w[8..], q1) ^ pat;
                let mask = !0u64 << (64 - 2 * r1);
                n += (!(y | (y >> 1)) & LO & mask).count_ones();
            }
        }
        n as u64
    }

    #[inline(always)]
    fn block_counts_one(w: &[u32], c: u8) -> u64 {
        let i = (c as usize) << 1;
        (w[i] as u64) | ((w[i + 1] as u64) << 32)
    }

    #[inline(always)]
    fn block_counts(w: &[u32]) -> [u64; 4] {
        [
            (w[0] as u64) | ((w[1] as u64) << 32),
            (w[2] as u64) | ((w[3] as u64) << 32),
            (w[4] as u64) | ((w[5] as u64) << 32),
            (w[6] as u64) | ((w[7] as u64) << 32),
        ]
    }

    /// bwt_occ: occurrences of c in B[0, k]
    #[inline]
    pub fn occ(&self, k: u64, c: u8) -> u64 {
        if k == self.seq_len {
            return self.l2[c as usize + 1] - self.l2[c as usize];
        }
        if k == u64::MAX {
            return 0;
        }
        let k = k - (k >= self.primary) as u64;
        let w = self.block(k);
        Self::block_counts(w)[c as usize] + Self::count1(w, (k & 127) + 1, c)
    }

    #[inline]
    pub fn occ4(&self, k: u64) -> [u64; 4] {
        if k == u64::MAX {
            return [0; 4];
        }
        let k = k - (k >= self.primary) as u64;
        let w = self.block(k);
        let mut cnt = Self::block_counts(w);
        Self::count4(w, (k & 127) + 1, &mut cnt);
        cnt
    }

    #[inline]
    pub fn occ4_2(&self, k: u64, l: u64) -> ([u64; 4], [u64; 4]) {
        let k2 = k.wrapping_sub((k >= self.primary) as u64);
        let l2 = l.wrapping_sub((l >= self.primary) as u64);
        if (l2 >> OCC_INTV_SHIFT) != (k2 >> OCC_INTV_SHIFT) || k == u64::MAX || l == u64::MAX {
            (self.occ4(k), self.occ4(l))
        } else {
            let w = self.block(k2);
            let mut ck = Self::block_counts(w);
            let m1 = (k2 & 127) + 1;
            let m2 = (l2 & 127) + 1;
            Self::count4(w, m1, &mut ck);
            let mut cl = ck;
            Self::count4_range(w, m1, m2, &mut cl);
            (ck, cl)
        }
    }

    #[inline]
    pub fn occ1_2(&self, k: u64, l: u64, c: u8) -> (u64, u64) {
        let k2 = k.wrapping_sub((k >= self.primary) as u64);
        let l2 = l.wrapping_sub((l >= self.primary) as u64);
        if (l2 >> OCC_INTV_SHIFT) != (k2 >> OCC_INTV_SHIFT) || k == u64::MAX || l == u64::MAX {
            (self.occ(k, c), self.occ(l, c))
        } else {
            let w = self.block(k2);
            let base = Self::block_counts_one(w, c);
            let m1 = (k2 & 127) + 1;
            let m2 = (l2 & 127) + 1;
            let ck = base + Self::count1(w, m1, c);
            let cl = ck + Self::count1_range(w, m1, m2, c);
            (ck, cl)
        }
    }

    #[inline(always)]
    pub fn extend_single(&self, ik: &Intv, c: u8, is_back: bool) -> (u64, u64) {
        let nb = (!is_back) as usize;
        let k = ik.x[nb].wrapping_sub(1);
        let l = k.wrapping_add(ik.x[2]);
        if ik.x[2] == 1 {
            if l == self.primary || l == u64::MAX {
                return (0, 0);
            }
            let l2 = l - (l >= self.primary) as u64;
            if self.b0(l2) != c {
                return (0, 0);
            }
            return (self.l2[c as usize] + 1 + self.occ(k, c), 1);
        }
        let (tk, tl) = self.occ1_2(k, l, c);
        (self.l2[c as usize] + 1 + tk, tl.wrapping_sub(tk))
    }

    /// Exact bidirectional forward step for a single base `c`.
    /// When `ik.x[2] == 1`, avoids `occ4_2` entirely (0 occ calls on mismatch, 1 occ call on match).
    /// When `c == 0` or `c == 3`, computes `ok[c].x[0]` from `occ1_2` without counting the other 3 bases.
    #[inline(always)]
    pub fn extend_fwd_one(&self, ik: &Intv, c: u8) -> Intv {
        if ik.x[2] == 1 {
            let l = ik.x[1];
            if l == self.primary || l == u64::MAX {
                return Intv::default();
            }
            let l2 = l - (l >= self.primary) as u64;
            if self.b0(l2) != c {
                return Intv::default();
            }
            let k = l.wrapping_sub(1);
            let tk = self.occ(k, c);
            return Intv {
                x: [ik.x[0], self.l2[c as usize] + 1 + tk, 1],
                info: 0,
            };
        }
        if c == 0 || c == 3 {
            let k = ik.x[1].wrapping_sub(1);
            let l = k.wrapping_add(ik.x[2]);
            let (tk, tl) = self.occ1_2(k, l, c);
            let x2 = tl.wrapping_sub(tk);
            let x0 = if c == 0 {
                ik.x[0] + ik.x[2] - x2
            } else {
                ik.x[0] + (ik.x[1] <= self.primary && ik.x[1] + ik.x[2] > self.primary) as u64
            };
            return Intv {
                x: [x0, self.l2[c as usize] + 1 + tk, x2],
                info: 0,
            };
        }
        let mut ok = [Intv::default(); 4];
        self.extend(ik, &mut ok, false);
        ok[c as usize]
    }

    #[inline]
    pub fn set_intv(&self, c: u8, ik: &mut Intv) {
        let c = c as usize;
        ik.x[0] = self.l2[c] + 1;
        ik.x[2] = self.l2[c + 1] - self.l2[c];
        ik.x[1] = self.l2[3 - c] + 1;
        ik.info = 0;
    }

    #[inline]
    pub fn extend(&self, ik: &Intv, ok: &mut [Intv; 4], is_back: bool) {
        let nb = (!is_back) as usize;
        let b = is_back as usize;
        let (tk, tl) = self.occ4_2(ik.x[nb].wrapping_sub(1), ik.x[nb].wrapping_sub(1).wrapping_add(ik.x[2]));
        for i in 0..4 {
            ok[i].x[nb] = self.l2[i] + 1 + tk[i];
            ok[i].x[2] = tl[i].wrapping_sub(tk[i]);
        }
        ok[3].x[b] = ik.x[b] + (ik.x[nb] <= self.primary && ik.x[nb] + ik.x[2] > self.primary) as u64;
        ok[2].x[b] = ok[3].x[b] + ok[3].x[2];
        ok[1].x[b] = ok[2].x[b] + ok[2].x[2];
        ok[0].x[b] = ok[1].x[b] + ok[1].x[2];
    }

    #[inline(always)]
    fn inv_psi(&self, k: u64) -> u64 {
        if k == self.primary {
            return 0;
        }
        let k2 = k - (k > self.primary) as u64;
        let w = self.block(k2);
        let c = ((w[(8 + ((k2 & 0x7f) >> 4)) as usize] >> (((!k2) & 15) << 1)) & 3) as usize;
        let occ = Self::block_counts_one(w, c as u8) + Self::count1(w, (k2 & 127) + 1, c as u8);
        self.l2[c] + occ
    }

    #[inline(always)]
    fn prefetch_ptr<T>(p: *const T) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            _mm_prefetch(p as *const i8, _MM_HINT_T0);
        }
    }

    /// Resolve many suffix-array lookups at once: the dependent LF-walks of
    /// independent lookups are interleaved with software prefetch so their
    /// cache misses overlap (identical results to `sa()`).
    pub fn sa_batch(&self, ks: &[u64], out: &mut Vec<u64>) {
        const LANES: usize = 24;
        out.clear();
        out.resize(ks.len(), 0);
        let mask = self.sa_intv - 1;
        let n = ks.len();
        if n == 0 {
            return;
        }
        // lane state: (k, steps, idx, phase) phase 0 = walking, 1 = sa fetch pending
        let mut lk = [0u64; LANES];
        let mut ls = [0u64; LANES];
        let mut li = [usize::MAX; LANES];
        let mut lp = [0u8; LANES];
        let mut next = 0usize;
        let mut active = 0usize;
        let bwtp = self.bwt.as_ptr();
        let prefetch_k = |k: u64| {
            let kk = k - (k >= self.primary) as u64;
            let s = ((kk >> 7) << 4) as usize;
            Self::prefetch_ptr(unsafe { bwtp.add(s) });
        };
        for l in 0..LANES.min(n) {
            lk[l] = ks[next];
            ls[l] = 0;
            li[l] = next;
            lp[l] = 0;
            prefetch_k(lk[l]);
            next += 1;
            active += 1;
        }
        while active > 0 {
            for l in 0..LANES {
                if li[l] == usize::MAX {
                    continue;
                }
                let k = lk[l];
                if lp[l] == 1 {
                    out[li[l]] = ls[l].wrapping_add(self.sa_at(k / self.sa_intv));
                    if next < n {
                        lk[l] = ks[next];
                        ls[l] = 0;
                        li[l] = next;
                        lp[l] = 0;
                        prefetch_k(lk[l]);
                        next += 1;
                    } else {
                        li[l] = usize::MAX;
                        active -= 1;
                    }
                    continue;
                }
                if k & mask != 0 {
                    let nk = self.inv_psi(k);
                    lk[l] = nk;
                    ls[l] += 1;
                    if nk & mask != 0 {
                        prefetch_k(nk);
                    } else {
                        lp[l] = 1;
                        let i = nk / self.sa_intv;
                        if i > 0 {
                            Self::prefetch_ptr(unsafe { self.sa_ptr.add(i as usize - 1) });
                        }
                    }
                } else {
                    lp[l] = 1;
                    let i = k / self.sa_intv;
                    if i > 0 {
                        Self::prefetch_ptr(unsafe { self.sa_ptr.add(i as usize - 1) });
                    }
                }
            }
        }
    }

}
