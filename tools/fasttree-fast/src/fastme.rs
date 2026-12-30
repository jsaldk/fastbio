//! Accelerated minimum-evolution profile kernels (ProfileDist, AverageProfile
//! vectors). Same exactness contract as `fastml`: per-position values in
//! upstream operation order (SIMD lanes = independent positions), reductions
//! across positions folded sequentially in position order.

use crate::kernels::{self, AvgArgs, PdArgs};
use crate::pool;
use crate::types::*;
use std::cell::RefCell;

thread_local! {
    static PD_OFFS: RefCell<Vec<[usize; 3]>> = const { RefCell::new(Vec::new()) };
    static PD_W: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static PD_PC: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Positions per parallel chunk.
const CHUNK: usize = 512;
/// Profiles shorter than this are handled on the calling thread. Only 20-state
/// profiles are split: for 4 states the sequential fold dominates and the
/// prefix scan plus fork-join would cost more than the pieces.
const MIN_PAR_POS: usize = 4096;
/// 4-state profiles: the split pays off only for long alignments.
const MIN_PAR_POS_NT: usize = 8192;

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    fn at(&self, i: usize) -> *mut T {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { self.0.add(i) }
    }
}

#[inline(always)]
fn has_vec(w: f64, c: u8) -> bool {
    (w > 0.0) & (c == NOCODE)
}

/// Vector index of p1/p2 (and optionally of an output profile) at each chunk start.
/// CHUNK is a multiple of 64 (8 u64 words), so popcount over vec_mask is exact.
fn prefix_into(p1: &Profile, p2: &Profile, out: Option<&Profile>, np: usize, offs: &mut Vec<[usize; 3]>) {
    let n_chunks = (np + CHUNK - 1) / CHUNK;
    offs.clear();
    offs.reserve(n_chunks + 1);
    let (mut a, mut b, mut o) = (0usize, 0usize, 0usize);
    let nw = Profile::mask_words(np);
    let use_mask = p1.vec_mask.len() == nw
        && p2.vec_mask.len() == nw
        && out.map_or(true, |op| op.vec_mask.len() == nw);
    if use_mask {
        const WORDS_PER_CHUNK: usize = CHUNK / 64;
        for c in 0..n_chunks {
            offs.push([a, b, o]);
            let w0 = c * WORDS_PER_CHUNK;
            let w1 = (w0 + WORDS_PER_CHUNK).min(nw);
            for w in w0..w1 {
                a += p1.vec_mask[w].count_ones() as usize;
                b += p2.vec_mask[w].count_ones() as usize;
                if let Some(op) = out {
                    o += op.vec_mask[w].count_ones() as usize;
                }
            }
        }
        offs.push([a, b, o]);
        return;
    }
    for c in 0..n_chunks {
        offs.push([a, b, o]);
        let end = ((c + 1) * CHUNK).min(np);
        for i in c * CHUNK..end {
            a += has_vec(p1.weights[i], p1.codes[i]) as usize;
            b += has_vec(p2.weights[i], p2.codes[i]) as usize;
            if let Some(op) = out {
                o += has_vec(op.weights[i], op.codes[i]) as usize;
            }
        }
    }
    offs.push([a, b, o]);
}

fn pd_args(p1: &Profile, p2: &Profile, np: usize, dmat: Option<&DistanceMatrix>, nc: usize) -> PdArgs {
    let nw = Profile::mask_words(np);
    let has_m = p1.active_mask.len() == nw
        && p2.active_mask.len() == nw
        && p1.vec_mask.len() == nw
        && p2.vec_mask.len() == nw;
    PdArgs {
        nc: nc as i32,
        w1: p1.weights.as_ptr(),
        w2: p2.weights.as_ptr(),
        c1: p1.codes.as_ptr(),
        c2: p2.codes.as_ptr(),
        v1: p1.vectors.as_ptr(),
        v2: p2.vectors.as_ptr(),
        cd2: if p2.code_dist.is_empty() { std::ptr::null() } else { p2.code_dist.as_ptr() },
        dist: dmat.map(|d| d.distances.as_ptr() as *const f64).unwrap_or(std::ptr::null()),
        code_freq: dmat.map(|d| d.code_freq.as_ptr() as *const f64).unwrap_or(std::ptr::null()),
        eigenval: dmat.map(|d| d.eigenval.as_ptr()).unwrap_or(std::ptr::null()),
        act1: if has_m { p1.active_mask.as_ptr() } else { std::ptr::null() },
        act2: if has_m { p2.active_mask.as_ptr() } else { std::ptr::null() },
        vec1: if has_m { p1.vec_mask.as_ptr() } else { std::ptr::null() },
        vec2: if has_m { p2.vec_mask.as_ptr() } else { std::ptr::null() },
    }
}

/// Returns (top, denom) of ProfileDist.
pub fn profile_dist_sums(p1: &Profile, p2: &Profile, np: usize, dmat: Option<&DistanceMatrix>, nc: usize) -> (f64, f64) {
    assert!(p1.weights.len() >= np && p2.weights.len() >= np);
    if !p2.code_dist.is_empty() {
        assert!(p2.code_dist.len() >= np * nc);
    }
    let g = pd_args(p1, p2, np, dmat, nc);
    let (mut top, mut denom) = (0.0f64, 0.0f64);
    let par_ok = if (nc == MAXCODES || np >= MIN_PAR_POS_NT) && np >= MIN_PAR_POS && pool::avail_threads() > 1 {
        if !g.act1.is_null() {
            let n_act: usize = p1
                .active_mask
                .iter()
                .zip(p2.active_mask.iter())
                .map(|(&a, &b)| (a & b).count_ones() as usize)
                .sum();
            n_act >= if nc == MAXCODES { 2048 } else { 4096 }
        } else {
            true
        }
    } else {
        false
    };
    if par_ok {
        let mut offs = PD_OFFS.with(|b| std::mem::take(&mut *b.borrow_mut()));
        let mut w = PD_W.with(|b| std::mem::take(&mut *b.borrow_mut()));
        let mut pc = PD_PC.with(|b| std::mem::take(&mut *b.borrow_mut()));
        prefix_into(p1, p2, None, np, &mut offs);
        let n_chunks = offs.len() - 1;
        assert!(offs[n_chunks][0] == p1.n_vectors as usize && offs[n_chunks][1] == p2.n_vectors as usize);
        w.clear();
        w.reserve(np);
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { w.set_len(np) };
        pc.clear();
        pc.reserve(np);
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { pc.set_len(np) };
        let (pw, pp) = (SyncPtr(w.as_mut_ptr()), SyncPtr(pc.as_mut_ptr()));
        let gp = SyncPtr(&g as *const PdArgs as *mut PdArgs);
        pool::par_blocks(n_chunks, &|c| {
            let start = c * CHUNK;
            let end = (start + CHUNK).min(np);
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let mut h = unsafe { std::ptr::read(gp.at(0)) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            h.v1 = unsafe { h.v1.add(offs[c][0] * nc) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            h.v2 = unsafe { h.v2.add(offs[c][1] * nc) };
            let mut used = [0i64; 2];
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { kernels::ft_pd_pieces(&h, start as i32, end as i32, pw.at(start), pp.at(start), used.as_mut_ptr()) };
        });
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { kernels::ft_pd_fold(np as i32, w.as_ptr(), pc.as_ptr(), &mut top, &mut denom) };
        PD_OFFS.with(|b| *b.borrow_mut() = offs);
        PD_W.with(|b| *b.borrow_mut() = w);
        PD_PC.with(|b| *b.borrow_mut() = pc);
    } else {
        let mut used = [0i64; 2];
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { kernels::ft_profile_dist(&g, np as i32, &mut top, &mut denom, used.as_mut_ptr()) };
        assert!(used[0] == p1.n_vectors as i64 && used[1] == p2.n_vectors as i64);
    }
    (top, denom)
}

/// Fill the vectors of an averaged profile whose weights/codes are already set.
pub fn average_vectors(p1: &Profile, p2: &Profile, out: &mut Profile, np: usize, dmat: Option<&DistanceMatrix>,
                       bionj_weight: f64, nc: usize) {
    let nw = Profile::mask_words(np);
    let has_m = p1.vec_mask.len() == nw && p2.vec_mask.len() == nw && out.vec_mask.len() == nw;
    let g = AvgArgs {
        nc: nc as i32,
        w1: p1.weights.as_ptr(),
        w2: p2.weights.as_ptr(),
        c1: p1.codes.as_ptr(),
        c2: p2.codes.as_ptr(),
        v1: p1.vectors.as_ptr(),
        v2: p2.vectors.as_ptr(),
        wo: out.weights.as_ptr(),
        co: out.codes.as_ptr(),
        vo: out.vectors.as_mut_ptr(),
        bw: bionj_weight,
        code_freq: dmat.map(|d| d.code_freq.as_ptr() as *const f64).unwrap_or(std::ptr::null()),
        eigentot: dmat.map(|d| d.eigentot.as_ptr()).unwrap_or(std::ptr::null()),
        tol: F_POST_TOTAL_TOLERANCE,
        vec1: if has_m { p1.vec_mask.as_ptr() } else { std::ptr::null() },
        vec2: if has_m { p2.vec_mask.as_ptr() } else { std::ptr::null() },
        vec_o: if has_m { out.vec_mask.as_ptr() } else { std::ptr::null() },
    };
    let min_vecs = if nc == MAXCODES { 1024 } else { 2048 };
    if (nc == MAXCODES || np >= MIN_PAR_POS_NT)
        && np >= MIN_PAR_POS
        && out.n_vectors as usize >= min_vecs
        && pool::avail_threads() > 1
    {
        let mut offs = PD_OFFS.with(|b| std::mem::take(&mut *b.borrow_mut()));
        prefix_into(p1, p2, Some(out), np, &mut offs);
        let n_chunks = offs.len() - 1;
        assert!(offs[n_chunks] == [p1.n_vectors as usize, p2.n_vectors as usize, out.n_vectors as usize]);
        let gp = SyncPtr(&g as *const AvgArgs as *mut AvgArgs);
        pool::par_blocks(n_chunks, &|c| {
            let start = c * CHUNK;
            let end = (start + CHUNK).min(np);
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let mut h = unsafe { std::ptr::read(gp.at(0)) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            h.v1 = unsafe { h.v1.add(offs[c][0] * nc) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            h.v2 = unsafe { h.v2.add(offs[c][1] * nc) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            h.vo = unsafe { h.vo.add(offs[c][2] * nc) };
            let mut used = [0i64; 3];
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { kernels::ft_avg_vectors(&h, start as i32, end as i32, used.as_mut_ptr()) };
        });
        PD_OFFS.with(|b| *b.borrow_mut() = offs);
    } else {
        let mut used = [0i64; 3];
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { kernels::ft_avg_vectors(&g, 0, np as i32, used.as_mut_ptr()) };
        assert!(used == [p1.n_vectors as i64, p2.n_vectors as i64, out.n_vectors as i64]);
    }
}
