//! Parallel UPGMA v9 (`fixed_musclesupg_double_realloc_nobk_halfmtx_memsave_v9`)
//! operating in-place on `DistanceMatrix`'s contiguous upper-triangle slab.
//!
//! Adapted from `yih0nk/fast-mafft` v10 (`mltaln9.c:8758-9690`) and
//! `BioCode-Commons/NuMAFFT`, preserving exact strict-`<` first-index-wins
//! tie-breaking and non-finite sentinel semantics across 1..N threads.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::distance::DistanceMatrix;
use crate::topology::{CompactStep, CompactTree, TreeChild};

use super::ClusterMethod;

const K: usize = 16;
const KP1: usize = K + 1;
const PARMIN: usize = 2048;
const PD: usize = 12;
const CHUNKMIN: usize = 256;
const SYNCF: f64 = 50.0;

const KIND_BAND: u64 = 0;
const KIND_ROWS: u64 = 1;
const KIND_UPDATE: u64 = 2;
const KIND_RESCAN: u64 = 3;
const KIND_QUIT: u64 = 4;

#[inline(always)]
fn pack_word(epoch: u64, kind: u64, nch: usize, idx: usize) -> u64 {
    ((epoch & 0xfffff) << 44)
        | ((kind & 0xf) << 40)
        | (((nch as u64) & 0xfffff) << 20)
        | ((idx as u64) & 0xfffff)
}

#[inline(always)]
fn word_kind(w: u64) -> u64 {
    (w >> 40) & 0xf
}

#[inline(always)]
fn word_nch(w: u64) -> usize {
    ((w >> 20) & 0xfffff) as usize
}

#[inline(always)]
fn word_idx(w: u64) -> usize {
    (w & 0xfffff) as usize
}

#[derive(Clone, Copy)]
struct U9E {
    v: f64,
    r: u32,
}

impl U9E {
    const NONE: Self = Self { v: f64::MAX, r: u32::MAX };
}

#[inline(always)]
fn u9_less(v1: f64, r1: u32, v2: f64, r2: u32) -> bool {
    v1 < v2 || (v1 == v2 && v1 < f64::MAX && r1 < r2)
}

#[inline(always)]
fn u9_rank(pos: usize, j: usize, n: usize) -> u32 {
    if j > pos { j as u32 } else { (j + n) as u32 }
}

#[inline(always)]
fn u9_node(r: u32, n: usize) -> usize {
    let ru = r as usize;
    if ru < n { ru } else { ru - n }
}

#[inline(always)]
fn u9_topk(e: &mut [U9E], np: &mut usize, wp: &mut usize, v: f64, r: u32) {
    if !(v < f64::MAX) {
        return;
    }
    let n = *np;
    if n < KP1 {
        e[n] = U9E { v, r };
        let nn = n + 1;
        *np = nn;
        if nn == KP1 {
            let mut w = 0usize;
            for k in 1..KP1 {
                if u9_less(e[w].v, e[w].r, e[k].v, e[k].r) {
                    w = k;
                }
            }
            *wp = w;
        }
        return;
    }
    let mut w = *wp;
    if u9_less(v, r, e[w].v, e[w].r) {
        e[w] = U9E { v, r };
        w = 0;
        for k in 1..KP1 {
            if u9_less(e[w].v, e[w].r, e[k].v, e[k].r) {
                w = k;
            }
        }
        *wp = w;
    }
}

#[inline(always)]
fn u9_mergetk(out: &mut [U9E; KP1], chunks: &[U9E], counts: &[u8], nch: usize) -> usize {
    let mut n = 0usize;
    let mut w = 0usize;
    for c in 0..nch {
        let cnt = counts[c] as usize;
        let base = c * KP1;
        for k in 0..cnt {
            let e = chunks[base + k];
            u9_topk(out, &mut n, &mut w, e.v, e.r);
        }
    }
    n
}

#[inline]
fn u9_findpos(act: &[u32], pos: u32) -> usize {
    act.binary_search(&pos).expect("active node missing from act[]")
}

#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

/// Interior-mutable work state shared with the persistent worker scope.
///
/// Safety invariant: all scalar phase parameters are written by the coordinator
/// strictly before `next.store(..., Release)` and read by workers strictly
/// after `next.fetch_add(..., AcqRel)`. All slice mutations inside a phase
/// touch strictly disjoint indices per chunk; workers signal completion via
/// `done.fetch_add(..., Release)` and the coordinator waits on
/// `done.load(Acquire) == nch` before reading results.
struct U9Data {
    nseq: usize,
    method: ClusterMethod,
    // Backing upper-triangle distance matrix (owned via raw ptr + offsets).
    data_ptr: *mut f64,
    offsets_ptr: *const usize,
    // Active cluster array and liveness flags.
    act: Vec<u32>,
    nact: usize,
    nalive: usize,
    ndead: usize,
    lastq: usize,
    alive: Vec<u8>,
    mindisfrom: Vec<f64>,
    nearest: Vec<u32>,
    im: usize,
    jm: usize,
    last: usize,
    // Top-K certified shortlists.
    lst: Vec<u32>,
    lcnt: Vec<i8>,
    thv: Vec<f64>,
    thr: Vec<u32>,
    // Phase chunking.
    chunksize: usize,
    nchunks: usize,
    // Update phase per-chunk outputs.
    cand: Vec<u32>,
    ccnt: Vec<u32>,
    cv: Vec<f64>,
    cj: Vec<u32>,
    mv: Vec<f64>,
    mi: Vec<u32>,
    tk: Vec<U9E>,
    tkn: Vec<u8>,
    // Rescan phase per-chunk outputs.
    nfull: usize,
    full: Vec<u32>,
    fullpos: Vec<usize>,
    p1v: Vec<f64>,
    p1j: Vec<u32>,
    p2v: Vec<f64>,
    p2j: Vec<u32>,
    ftk: Vec<U9E>,
    ftkn: Vec<u8>,
    // Init sweep temporary buffers.
    bandlo: Vec<usize>,
    rowlo: Vec<usize>,
    colv: Vec<f64>,
    colj: Vec<u32>,
    cthv: Vec<f64>,
    ctn: Vec<u8>,
    ctw: Vec<u8>,
    ctop: Vec<U9E>,
}

struct U9Shared {
    inner: UnsafeCell<U9Data>,
    nth: usize,
    npart: AlignedAtomicUsize,
    next: AlignedAtomicU64,
    done: AlignedAtomicUsize,
}

// SAFETY: Synchronized via `next` (Release/AcqRel) and `done` (Release/Acquire)
// barriers; concurrent workers access strictly disjoint chunks.
unsafe impl Sync for U9Shared {}

impl U9Data {
    #[inline(always)]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn get_dist(&self, i: usize, j: usize) -> f64 {
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let off = *self.offsets_ptr.add(lo) + (hi - lo - 1);
            *self.data_ptr.add(off)
        }
    }

    #[inline(always)]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn set_dist(&self, i: usize, j: usize, val: f64) {
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let off = *self.offsets_ptr.add(lo) + (hi - lo - 1);
            *self.data_ptr.add(off) = val;
        }
    }

    #[inline(always)]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn set_list_raw(
        lst_ptr: *mut u32,
        lcnt_ptr: *mut i8,
        thv_ptr: *mut f64,
        thr_ptr: *mut u32,
        i: usize,
        e: &[U9E],
        n: usize,
    ) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let l = lst_ptr.add(i * K);
            if n <= K {
                for k in 0..n {
                    *l.add(k) = e[k].r;
                }
                *lcnt_ptr.add(i) = n as i8;
                *thv_ptr.add(i) = f64::MAX;
                *thr_ptr.add(i) = u32::MAX;
                return;
            }
            let mut w = 0usize;
            for k in 1..n {
                if u9_less(e[w].v, e[w].r, e[k].v, e[k].r) {
                    w = k;
                }
            }
            *thv_ptr.add(i) = e[w].v;
            *thr_ptr.add(i) = e[w].r;
            let mut dst = 0usize;
            for k in 0..n {
                if k != w {
                    *l.add(dst) = e[k].r;
                    dst += 1;
                }
            }
            *lcnt_ptr.add(i) = K as i8;
        }
    }

    #[inline(always)]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn set_list(&mut self, i: usize, e: &[U9E], n: usize) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            Self::set_list_raw(
                self.lst.as_mut_ptr(),
                self.lcnt.as_mut_ptr(),
                self.thv.as_mut_ptr(),
                self.thr.as_mut_ptr(),
                i,
                e,
                n,
            );
        }
    }

    #[inline(always)]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn list_add_raw(
        lst_ptr: *mut u32,
        lcnt_ptr: *mut i8,
        alive_ptr: *const u8,
        nseq: usize,
        i: usize,
        im: usize,
        jm: usize,
    ) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let mut n = *lcnt_ptr.add(i) as usize;
            let r = u9_rank(i, im, nseq);
            let l = lst_ptr.add(i * K);
            for k in 0..n {
                if *l.add(k) == r {
                    return;
                }
            }
            if n == K {
                let mut m = 0usize;
                for k in 0..K {
                    let rk = *l.add(k);
                    let x = u9_node(rk, nseq);
                    if *alive_ptr.add(x) != 0 && x != jm {
                        *l.add(m) = rk;
                        m += 1;
                    }
                }
                n = m;
            }
            if n < K {
                *l.add(n) = r;
                *lcnt_ptr.add(i) = (n + 1) as i8;
            } else {
                *lcnt_ptr.add(i) = -1;
            }
        }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn list_scan(&self, pos: usize) -> Option<(f64, usize)> {
        let n = self.lcnt[pos];
        if n < 0 {
            return None;
        }
        let nsq = self.nseq;
        let lst = &self.lst[pos * K..pos * K + n as usize];
        let mut m = f64::MAX;
        let mut br = u32::MAX;
        for &r in lst {
            let j = u9_node(r, nsq);
            if self.alive[j] == 0 {
                continue;
            }
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            let t = unsafe { self.get_dist(pos, j) };
            if u9_less(t, r, m, br) {
                m = t;
                br = r;
            }
        }
        if br == u32::MAX || !u9_less(m, br, self.thv[pos], self.thr[pos]) {
            return None;
        }
        Some((m, u9_node(br, nsq)))
    }

    /// Sweep 1: column bands `[bandlo[b]..bandlo[b+1])`, reading rows sequentially.
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn run_band(&self, b: usize) {
        let lo = self.bandlo[b];
        let hi = self.bandlo[b + 1];
        if lo >= hi {
            return;
        }
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let nsq = self.nseq;
            let colv = self.colv.as_ptr() as *mut f64;
            let colj = self.colj.as_ptr() as *mut u32;
            let cthv = self.cthv.as_ptr() as *mut f64;
            let ctn = self.ctn.as_ptr() as *mut u8;
            let ctw = self.ctw.as_ptr() as *mut u8;
            let ctop = self.ctop.as_ptr() as *mut U9E;

            for j in lo..hi {
                *colv.add(j) = f64::MAX;
                *colj.add(j) = 0;
                *cthv.add(j) = f64::MAX;
                *ctn.add(j) = 0;
                *ctw.add(j) = 0;
            }
            let i_end = hi.saturating_sub(1);
            for i in 0..i_end {
                let j0 = lo.max(i + 1);
                let row_base = *self.offsets_ptr.add(i);
                let row_ptr = self.data_ptr.add(row_base + (j0 - i - 1));
                let r_i = (i + nsq) as u32;
                let len = hi - j0;
                for off in 0..len {
                    let j = j0 + off;
                    let t = *row_ptr.add(off);
                    if t < *colv.add(j) {
                        *colv.add(j) = t;
                        *colj.add(j) = i as u32;
                    }
                    if t < *cthv.add(j) {
                        let e = std::slice::from_raw_parts_mut(ctop.add(j * KP1), KP1);
                        let mut np = *ctn.add(j) as usize;
                        let mut wp = *ctw.add(j) as usize;
                        u9_topk(e, &mut np, &mut wp, t, r_i);
                        *ctn.add(j) = np as u8;
                        *ctw.add(j) = wp as u8;
                        if np == KP1 {
                            *cthv.add(j) = e[wp].v;
                        }
                    }
                }
            }
        }
    }

    /// Sweep 2: row chunks `[rowlo[c]..rowlo[c+1])`, sequential forward scan + merge column part.
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn run_rows(&self, c: usize) {
        let a = self.rowlo[c];
        let b2 = self.rowlo[c + 1];
        let nsq = self.nseq;
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let mindis_ptr = self.mindisfrom.as_ptr() as *mut f64;
            let near_ptr = self.nearest.as_ptr() as *mut u32;
            let lst_ptr = self.lst.as_ptr() as *mut u32;
            let lcnt_ptr = self.lcnt.as_ptr() as *mut i8;
            let thv_ptr = self.thv.as_ptr() as *mut f64;
            let thr_ptr = self.thr.as_ptr() as *mut u32;

            let mut tk = [U9E::NONE; KP1];
            let mut all = [U9E::NONE; KP1];
            for i in a..b2 {
                let row_ptr = self.data_ptr.add(*self.offsets_ptr.add(i));
                let row_len = nsq - i - 1;
                let mut m = f64::MAX;
                let mut mj = 0u32;
                let mut tkn = 0usize;
                let mut tkw = 0usize;
                let mut tk_bound = f64::MAX;
                for off in 0..row_len {
                    let t = *row_ptr.add(off);
                    let j = (i + 1 + off) as u32;
                    if t < m {
                        m = t;
                        mj = j;
                    }
                    if t < tk_bound {
                        u9_topk(&mut tk, &mut tkn, &mut tkw, t, j);
                        if tkn == KP1 {
                            tk_bound = tk[tkw].v;
                        }
                    }
                }
                if self.colv[i] < m {
                    m = self.colv[i];
                    mj = self.colj[i];
                }
                *mindis_ptr.add(i) = m;
                *near_ptr.add(i) = mj;

                let mut nn = 0usize;
                let mut w = 0usize;
                for k in 0..tkn {
                    u9_topk(&mut all, &mut nn, &mut w, tk[k].v, tk[k].r);
                }
                let ce = &self.ctop[i * KP1..i * KP1 + self.ctn[i] as usize];
                for &e in ce {
                    u9_topk(&mut all, &mut nn, &mut w, e.v, e.r);
                }
                Self::set_list_raw(lst_ptr, lcnt_ptr, thv_ptr, thr_ptr, i, &all, nn);
            }
        }
    }

    /// Update chunk `c` covering `act[a..b)`: updates distances to `im`,
    /// updates `mindisfrom`/`nearest`, maintains shortlists, tracks chunk min
    /// for next `im`, and gathers `im`'s new top-K+1 candidates.
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn run_update(&self, c: usize) {
        let a = c * self.chunksize;
        let b = self.nact.min(a + self.chunksize);
        let im = self.im;
        let jm = self.jm;
        let last = self.last;
        let nsq = self.nseq;
        let method = self.method;
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let act = self.act.as_ptr();
            let alive = self.alive.as_ptr();
            let mindis_ptr = self.mindisfrom.as_ptr() as *mut f64;
            let near_ptr = self.nearest.as_ptr() as *mut u32;
            let lst_ptr = self.lst.as_ptr() as *mut u32;
            let lcnt_ptr = self.lcnt.as_ptr() as *mut i8;
            let thv_ptr = self.thv.as_ptr();
            let thr_ptr = self.thr.as_ptr();
            let cand_ptr = (self.cand.as_ptr() as *mut u32).add(a);
            let tk_ptr = (self.tk.as_ptr() as *mut U9E).add(c * KP1);
            let tk = std::slice::from_raw_parts_mut(tk_ptr, KP1);

            let mut ncand = 0usize;
            let mut lv = 999.9f64;
            let mut lj = 0u32;
            let mut mv = f64::MAX;
            let mut mi = u32::MAX;
            let mut tkn = 0usize;
            let mut tkw = 0usize;

            for q in a..b {
                #[cfg(target_arch = "x86_64")]
                if q + PD < b {
                    let i2 = *act.add(q + PD) as usize;
                    if i2 < jm && *alive.add(i2) != 0 {
                        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                        let off_i2 = *self.offsets_ptr.add(i2);
                        _mm_prefetch(self.data_ptr.add(off_i2 + (jm - i2 - 1)) as *const i8, _MM_HINT_T0);
                        if i2 < im {
                            _mm_prefetch(self.data_ptr.add(off_i2 + (im - i2 - 1)) as *const i8, _MM_HINT_T0);
                        }
                    }
                }
                let i = *act.add(q) as usize;
                if i == im || i == jm || *alive.add(i) == 0 {
                    continue;
                }
                let d_im = self.get_dist(i, im);
                let d_jm = self.get_dist(i, jm);
                let new_dist = method.compute(d_im, d_jm);
                self.set_dist(i, im, new_dist);

                let mut md_i = *mindis_ptr.add(i);
                let mut nr_i = *near_ptr.add(i);
                if new_dist < md_i {
                    md_i = new_dist;
                    nr_i = im as u32;
                    *mindis_ptr.add(i) = md_i;
                    *near_ptr.add(i) = nr_i;
                }
                if new_dist < lv {
                    lv = new_dist;
                    lj = i as u32;
                }
                if nr_i == jm as u32 {
                    nr_i = im as u32;
                    *near_ptr.add(i) = nr_i;
                }
                if nr_i == im as u32 && new_dist > md_i {
                    *cand_ptr.add(ncand) = i as u32;
                    ncand += 1;
                } else if i != last && md_i < mv {
                    mv = md_i;
                    mi = i as u32;
                }

                if *lcnt_ptr.add(i) >= 0 && u9_less(new_dist, u9_rank(i, im, nsq), *thv_ptr.add(i), *thr_ptr.add(i)) {
                    Self::list_add_raw(lst_ptr, lcnt_ptr, alive, nsq, i, im, jm);
                }
                let r_im = u9_rank(im, i, nsq);
                if new_dist < f64::MAX && (tkn < KP1 || u9_less(new_dist, r_im, tk[tkw].v, tk[tkw].r)) {
                    u9_topk(tk, &mut tkn, &mut tkw, new_dist, r_im);
                }
            }

            *(self.ccnt.as_ptr() as *mut u32).add(c) = ncand as u32;
            *(self.cv.as_ptr() as *mut f64).add(c) = lv;
            *(self.cj.as_ptr() as *mut u32).add(c) = lj;
            *(self.mv.as_ptr() as *mut f64).add(c) = mv;
            *(self.mi.as_ptr() as *mut u32).add(c) = mi;
            *(self.tkn.as_ptr() as *mut u8).add(c) = tkn as u8;
        }
    }

    /// Full rescan chunk `c` over `act[a..b)` for every candidate in `full[0..nfull]`.
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn run_rescan(&self, c: usize) {
        let a = c * self.chunksize;
        let b = self.nact.min(a + self.chunksize);
        let nch = self.nchunks;
        let nsq = self.nseq;
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let act = self.act.as_ptr();
            let alive = self.alive.as_ptr();

            let p1v_ptr = self.p1v.as_ptr() as *mut f64;
            let p1j_ptr = self.p1j.as_ptr() as *mut u32;
            let p2v_ptr = self.p2v.as_ptr() as *mut f64;
            let p2j_ptr = self.p2j.as_ptr() as *mut u32;
            let ftk_ptr = self.ftk.as_ptr() as *mut U9E;
            let ftkn_ptr = self.ftkn.as_ptr() as *mut u8;

            for x in 0..self.nfull {
                let pos = self.full[x] as usize;
                let p = self.fullpos[x];
                let slot = x * nch + c;
                let tk = std::slice::from_raw_parts_mut(ftk_ptr.add(slot * KP1), KP1);
                let mut tkn = 0usize;
                let mut tkw = 0usize;
                let mut tk_bound = f64::MAX;

                // Forward part: j > pos (act[max(a, p+1)..b])
                let row_ptr = self.data_ptr.add(*self.offsets_ptr.add(pos));
                let mut m1 = f64::MAX;
                let mut j1 = 0u32;
                let fstart = a.max(p + 1);
                for q in fstart..b {
                    let j = *act.add(q) as usize;
                    if *alive.add(j) == 0 {
                        continue;
                    }
                    let t = *row_ptr.add(j - pos - 1);
                    if t < m1 {
                        m1 = t;
                        j1 = j as u32;
                    }
                    if t < tk_bound {
                        u9_topk(tk, &mut tkn, &mut tkw, t, j as u32);
                        if tkn == KP1 {
                            tk_bound = tk[tkw].v;
                        }
                    }
                }
                *p1v_ptr.add(slot) = m1;
                *p1j_ptr.add(slot) = j1;

                // Backward part: j < pos (act[a..min(b, p)])
                let mut m2 = f64::MAX;
                let mut j2 = 0u32;
                let bend = b.min(p);
                for q in a..bend {
                    #[cfg(target_arch = "x86_64")]
                    if q + PD < bend {
                        let jp = *act.add(q + PD) as usize;
                        if *alive.add(jp) != 0 {
                            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                            let off_jp = *self.offsets_ptr.add(jp);
                            _mm_prefetch(self.data_ptr.add(off_jp + (pos - jp - 1)) as *const i8, _MM_HINT_T0);
                        }
                    }
                    let j = *act.add(q) as usize;
                    if *alive.add(j) == 0 {
                        continue;
                    }
                    let t = *self.data_ptr.add(*self.offsets_ptr.add(j) + (pos - j - 1));
                    if t < m2 {
                        m2 = t;
                        j2 = j as u32;
                    }
                    if t < tk_bound {
                        u9_topk(tk, &mut tkn, &mut tkw, t, (j + nsq) as u32);
                        if tkn == KP1 {
                            tk_bound = tk[tkw].v;
                        }
                    }
                }
                *p2v_ptr.add(slot) = m2;
                *p2j_ptr.add(slot) = j2;
                *ftkn_ptr.add(slot) = tkn as u8;
            }
        }
    }
}

impl U9Shared {
    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn run_chunk(&self, kind: u64, c: usize) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let u = &*self.inner.get();
            match kind {
                KIND_BAND => u.run_band(c),
                KIND_ROWS => u.run_rows(c),
                KIND_UPDATE => u.run_update(c),
                KIND_RESCAN => u.run_rescan(c),
                _ => {}
            }
        }
    }

    fn claim(&self) {
        let mut ran = 0usize;
        loop {
            let w = self.next.0.fetch_add(1, Ordering::AcqRel);
            let kind = word_kind(w);
            let c = word_idx(w);
            if kind == KIND_QUIT || c >= word_nch(w) {
                break;
            }
            // SAFETY: chunk `c` was uniquely claimed by this thread in the active phase.
            unsafe { self.run_chunk(kind, c); }
            ran += 1;
        }
        if ran > 0 {
            self.done.0.fetch_add(ran, Ordering::Release);
        }
    }

    fn worker_loop(&self, id: usize) {
        let mut spins = 0u32;
        loop {
            let w = self.next.0.load(Ordering::Acquire);
            if word_kind(w) == KIND_QUIT {
                break;
            }
            if word_idx(w) < word_nch(w) && id < self.npart.0.load(Ordering::Relaxed) {
                self.claim();
                spins = 0;
                continue;
            }
            spins += 1;
            if spins < 20_000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    fn run_phase(&self, epoch: &mut u64, kind: u64, nch: usize, par: bool) {
        if par && self.nth > 1 && nch > 1 {
            *epoch += 1;
            self.done.0.store(0, Ordering::Relaxed);
            self.next.0.store(pack_word(*epoch, kind, nch, 0), Ordering::Release);
            self.claim();
            let mut spins = 0u32;
            while self.done.0.load(Ordering::Acquire) < nch {
                spins += 1;
                if spins < 20_000 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        } else {
            for c in 0..nch {
                // SAFETY: single-threaded phase; no concurrent workers active.
                unsafe { self.run_chunk(kind, c); }
            }
        }
    }

    fn set_chunks(&self, nitems: usize, par: bool) {
        // SAFETY: called only by coordinator between phases.
        let u = unsafe { &mut *self.inner.get() };
        if par && self.nth > 1 {
            let p = ((nitems as f64 / SYNCF).sqrt() as usize).clamp(2, self.nth);
            self.npart.0.store(p, Ordering::Relaxed);
            let mut nch = (2 * p).min(nitems.div_ceil(CHUNKMIN)).max(1);
            let csz = nitems.div_ceil(nch).max(1);
            nch = nitems.div_ceil(csz).max(1);
            u.chunksize = csz;
            u.nchunks = nch;
        } else {
            u.chunksize = nitems.max(1);
            u.nchunks = 1;
        }
    }
}

/// Build an O(N) [`CompactTree`] using parallel UPGMA v9 directly on `dist`.
pub(super) fn build_v9(mut dist: DistanceMatrix, method: ClusterMethod) -> CompactTree {
    let n = dist.nseq;
    if n <= 1 {
        return CompactTree::new(n);
    }
    if n == 2 {
        let d = dist.get(0, 1);
        let mut tree = CompactTree::new(2);
        tree.steps.push(CompactStep {
            left_child: TreeChild::Leaf(0),
            right_child: TreeChild::Leaf(1),
            left_rep: 0,
            right_rep: 1,
            left_size: 1,
            right_size: 1,
            left_length: d * 0.5,
            right_length: d * 0.5,
        });
        return tree;
    }

    let nth = rayon::current_num_threads().max(1);
    let mut parallel = nth > 1 && n >= PARMIN;
    let maxchunks = 2 * nth + 2;
    let nband = if parallel { (4 * nth).min(n / 4).max(1) } else { 1 };

    let mut bandlo = vec![0usize; nband + 1];
    let mut rowlo = vec![0usize; nband + 1];
    for b in 0..=nband {
        let frac = b as f64 / nband as f64;
        bandlo[b] = (n as f64 * frac.sqrt()) as usize;
        rowlo[b] = (n as f64 * (1.0 - (1.0 - frac).sqrt())) as usize;
    }
    bandlo[0] = 0;
    rowlo[0] = 0;
    bandlo[nband] = n;
    rowlo[nband] = n;

    let data_ptr = dist.as_mut_ptr();
    let offsets_ptr = dist.row_offsets().as_ptr();

    let shared = U9Shared {
        inner: UnsafeCell::new(U9Data {
            nseq: n,
            method,
            data_ptr,
            offsets_ptr,
            act: (0..n as u32).collect(),
            nact: n,
            nalive: n,
            ndead: 0,
            lastq: n - 1,
            alive: vec![1u8; n],
            mindisfrom: vec![f64::MAX; n],
            nearest: vec![0u32; n],
            im: 0,
            jm: 0,
            last: n - 1,
            lst: vec![0u32; n * K],
            lcnt: vec![-1i8; n],
            thv: vec![f64::MAX; n],
            thr: vec![u32::MAX; n],
            chunksize: n,
            nchunks: 1,
            cand: vec![0u32; n],
            ccnt: vec![0u32; maxchunks],
            cv: vec![999.9f64; maxchunks],
            cj: vec![0u32; maxchunks],
            mv: vec![f64::MAX; maxchunks],
            mi: vec![u32::MAX; maxchunks],
            tk: vec![U9E::NONE; maxchunks * KP1],
            tkn: vec![0u8; maxchunks],
            nfull: 0,
            full: vec![0u32; n],
            fullpos: vec![0usize; n],
            p1v: Vec::new(),
            p1j: Vec::new(),
            p2v: Vec::new(),
            p2j: Vec::new(),
            ftk: Vec::new(),
            ftkn: Vec::new(),
            bandlo,
            rowlo,
            colv: vec![f64::MAX; n],
            colj: vec![0u32; n],
            cthv: vec![f64::MAX; n],
            ctn: vec![0u8; n],
            ctw: vec![0u8; n],
            ctop: vec![U9E::NONE; n * KP1],
        }),
        nth,
        npart: AlignedAtomicUsize(AtomicUsize::new(nth)),
        next: AlignedAtomicU64(AtomicU64::new(pack_word(0, KIND_BAND, 0, 0))),
        done: AlignedAtomicUsize(AtomicUsize::new(0)),
    };

    let mut tree = CompactTree::new(n);

    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        if parallel {
            workers.reserve(nth - 1);
            for id in 1..nth {
                let sref = &shared;
                workers.push(scope.spawn(move || sref.worker_loop(id)));
            }
        }

        let mut epoch = 0u64;
        // Two-sweep sequential-access init.
        shared.npart.0.store(nth, Ordering::Relaxed);
        shared.run_phase(&mut epoch, KIND_BAND, nband, parallel);
        shared.run_phase(&mut epoch, KIND_ROWS, nband, parallel);

        // Release temporary init buffers immediately.
        // SAFETY: no phase is active; coordinator has exclusive access.
        let u = unsafe { &mut *shared.inner.get() };
        u.colv = Vec::new();
        u.colj = Vec::new();
        u.cthv = Vec::new();
        u.ctn = Vec::new();
        u.ctw = Vec::new();
        u.ctop = Vec::new();
        u.bandlo = Vec::new();
        u.rowlo = Vec::new();

        let mut node: Vec<TreeChild> = (0..n).map(|i| TreeChild::Leaf(i as u32)).collect();
        let rep: Vec<u32> = (0..n as u32).collect();
        let mut size: Vec<u32> = vec![1u32; n];
        let mut tmplen: Vec<f64> = vec![0.0f64; n];
        let mut candlist: Vec<u32> = Vec::with_capacity(n);
        let mut tkall = [U9E::NONE; KP1];
        let mut fcap = 0usize;

        // First minimum across act[0..lastq] (all active except last).
        let mut min_score = f64::MAX;
        let mut im = 0usize;
        for q in 0..u.lastq {
            let i = u.act[q] as usize;
            if u.mindisfrom[i] < min_score {
                min_score = u.mindisfrom[i];
                im = i;
            }
        }

        let mut steps_done = 0usize;
        while steps_done < n - 1 {
            if min_score == f64::MAX {
                break;
            }

            if parallel && u.nalive < PARMIN {
                epoch += 1;
                shared.next.0.store(pack_word(epoch, KIND_QUIT, 0, 0), Ordering::Release);
                for h in workers.drain(..) {
                    let _ = h.join();
                }
                parallel = false;
            }

            let jm_raw = u.nearest[im] as usize;
            if u.alive[jm_raw] == 0 {
                // Edge case (non-finite / >999.9 distances): rescan `im` and re-select min.
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                if let Some((m, j)) = unsafe { u.list_scan(im) } {
                    u.mindisfrom[im] = m;
                    u.nearest[im] = j as u32;
                } else {
                    u.nfull = 1;
                    u.full[0] = im as u32;
                    u.fullpos[0] = u9_findpos(&u.act[..u.nact], im as u32);
                    shared.set_chunks(u.nact, false);
                    if fcap < 1 {
                        fcap = 16;
                        u.p1v.resize(fcap, f64::MAX);
                        u.p1j.resize(fcap, 0);
                        u.p2v.resize(fcap, f64::MAX);
                        u.p2j.resize(fcap, 0);
                        u.ftk.resize(fcap * KP1, U9E::NONE);
                        u.ftkn.resize(fcap, 0);
                    }
                    shared.run_phase(&mut epoch, KIND_RESCAN, 1, false);
                    let mut m = u.p1v[0];
                    let mut j = u.p1j[0];
                    if u.p2v[0] < m {
                        m = u.p2v[0];
                        j = u.p2j[0];
                    }
                    u.mindisfrom[im] = m;
                    u.nearest[im] = j;
                    let nn = u9_mergetk(&mut tkall, &u.ftk, &u.ftkn, 1);
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe { u.set_list(im, &tkall, nn); }
                }
                min_score = f64::MAX;
                for q in 0..u.lastq {
                    let i = u.act[q] as usize;
                    if u.alive[i] != 0 && u.mindisfrom[i] < min_score {
                        min_score = u.mindisfrom[i];
                        im = i;
                    }
                }
                continue;
            }

            let (im_lo, jm_hi) = if im < jm_raw { (im, jm_raw) } else { (jm_raw, im) };
            let node_height = min_score * 0.5;
            let left_len = node_height - tmplen[im_lo];
            let right_len = node_height - tmplen[jm_hi];

            if let Ok(f) = std::env::var("RS_UPGMA_TRACE") {
                use std::io::Write;
                if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                    let _ = writeln!(
                        fp,
                        "step={} im={} jm={} min_score={:.18e} node_height={:.18e} left_len={:.18e} right_len={:.18e} tmplen_im={:.18e} tmplen_jm={:.18e}",
                        steps_done, im_lo, jm_hi, min_score, node_height, left_len, right_len, tmplen[im_lo], tmplen[jm_hi]
                    );
                }
            }

            tree.steps.push(CompactStep {
                left_child: node[im_lo],
                right_child: node[jm_hi],
                left_rep: rep[im_lo],
                right_rep: rep[jm_hi],
                left_size: size[im_lo],
                right_size: size[jm_hi],
                left_length: left_len,
                right_length: right_len,
            });

            node[im_lo] = TreeChild::Node(steps_done as u32);
            size[im_lo] += size[jm_hi];
            tmplen[im_lo] = node_height;
            steps_done += 1;

            if steps_done == n - 1 {
                break;
            }

            // Prepare update phase.
            u.im = im_lo;
            u.jm = jm_hi;
            let mut lq = u.lastq;
            while u.alive[u.act[lq] as usize] == 0 || u.act[lq] as usize == jm_hi {
                lq -= 1;
            }
            u.last = u.act[lq] as usize;
            u.mindisfrom[im_lo] = 999.9;

            shared.set_chunks(u.nact, parallel);
            let nch = u.nchunks;
            let csz = u.chunksize;
            shared.run_phase(&mut epoch, KIND_UPDATE, nch, parallel);

            candlist.clear();
            let mut bv = f64::MAX;
            let mut bi = u32::MAX;
            for c in 0..nch {
                if u.cv[c] < u.mindisfrom[im_lo] {
                    u.mindisfrom[im_lo] = u.cv[c];
                    u.nearest[im_lo] = u.cj[c];
                }
                let cnt = u.ccnt[c] as usize;
                let a = c * csz;
                candlist.extend_from_slice(&u.cand[a..a + cnt]);
                if u.mv[c] < bv {
                    bv = u.mv[c];
                    bi = u.mi[c];
                }
            }
            let nn = u9_mergetk(&mut tkall, &u.tk, &u.tkn, nch);
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { u.set_list(im_lo, &tkall, nn); }

            // Unlink jm BEFORE revalidation.
            u.alive[jm_hi] = 0;
            u.nalive -= 1;
            u.ndead += 1;
            while u.alive[u.act[u.lastq] as usize] == 0 {
                u.lastq -= 1;
            }
            if u.ndead > u.nact / 8 + 64 {
                let mut p = 0usize;
                for q in 0..u.nact {
                    let id = u.act[q];
                    if u.alive[id as usize] != 0 {
                        u.act[p] = id;
                        p += 1;
                    }
                }
                u.nact = p;
                u.ndead = 0;
                u.lastq = p - 1;
            }

            // Revalidation pass: fast shortlist check, collect misses for batch rescan.
            u.nfull = 0;
            for &id in &candlist {
                let i = id as usize;
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                if let Some((m, j)) = unsafe { u.list_scan(i) } {
                    u.mindisfrom[i] = m;
                    u.nearest[i] = j as u32;
                } else {
                    let nf = u.nfull;
                    u.full[nf] = id;
                    u.fullpos[nf] = u9_findpos(&u.act[..u.nact], id);
                    u.nfull = nf + 1;
                }
            }

            if u.nfull > 0 {
                let par_rescan = parallel && u.nfull * u.nact >= 4 * PARMIN;
                shared.set_chunks(u.nact, par_rescan);
                let rch = u.nchunks;
                let need = u.nfull * rch;
                if need > fcap {
                    fcap = need * 2;
                    u.p1v.resize(fcap, f64::MAX);
                    u.p1j.resize(fcap, 0);
                    u.p2v.resize(fcap, f64::MAX);
                    u.p2j.resize(fcap, 0);
                    u.ftk.resize(fcap * KP1, U9E::NONE);
                    u.ftkn.resize(fcap, 0);
                }
                shared.run_phase(&mut epoch, KIND_RESCAN, rch, par_rescan);
                for x in 0..u.nfull {
                    let pos = u.full[x] as usize;
                    let base = x * rch;
                    let mut m = f64::MAX;
                    let mut j = 0u32;
                    for c in 0..rch {
                        if u.p1v[base + c] < m {
                            m = u.p1v[base + c];
                            j = u.p1j[base + c];
                        }
                    }
                    for c in 0..rch {
                        if u.p2v[base + c] < m {
                            m = u.p2v[base + c];
                            j = u.p2j[base + c];
                        }
                    }
                    u.mindisfrom[pos] = m;
                    u.nearest[pos] = j;
                    let nn = u9_mergetk(
                        &mut tkall,
                        &u.ftk[base * KP1..(base + rch) * KP1],
                        &u.ftkn[base..base + rch],
                        rch,
                    );
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe { u.set_list(pos, &tkall, nn); }
                }
            }

            // Finish next-im selection including `im_lo` and recheck candidates.
            if im_lo != u.last {
                let d = u.mindisfrom[im_lo];
                if d < bv || (bi != u32::MAX && d == bv && (im_lo as u32) < bi) {
                    bv = d;
                    bi = im_lo as u32;
                }
            }
            for &id in &candlist {
                let i = id as usize;
                if i == u.last {
                    continue;
                }
                let d = u.mindisfrom[i];
                if d < bv || (bi != u32::MAX && d == bv && id < bi) {
                    bv = d;
                    bi = id;
                }
            }
            min_score = bv;
            if bi != u32::MAX {
                im = bi as usize;
            }
        }

        if parallel {
            epoch += 1;
            shared.next.0.store(pack_word(epoch, KIND_QUIT, 0, 0), Ordering::Release);
            for h in workers.drain(..) {
                let _ = h.join();
            }
        }
    });

    let _ = dist;
    tree
}
