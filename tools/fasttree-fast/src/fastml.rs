//! Accelerated (SIMD + multi-threaded) versions of the two ML hot spots,
//! PosteriorProfile and PairLogLk, for every model (JC, nucleotide matrix,
//! 20-state protein matrix).
//!
//! Exactness contract: every per-position quantity is computed with exactly the
//! upstream operation order (the C kernels vectorise across independent outputs
//! only), and every reduction across positions (the likelihood product with its
//! underflow rescaling) is performed sequentially in position order by the
//! calling thread. Results are therefore bit-identical to upstream for any
//! thread count and any SIMD level.

use crate::kernels::{self, AaMats};
use crate::opts::{counters, opts};
use crate::pool;
use crate::types::*;
use std::cell::RefCell;
use std::sync::Arc;

/// Active-site parallelism thresholds (for bitmask-accelerated paths).
const MIN_PAR_ACT_LK_AA: usize = 1536;
const MIN_TASK_ACT_LK_AA: usize = 768;
const MIN_PAR_ACT_POST_AA: usize = 1024;
const MIN_TASK_ACT_POST_AA: usize = 512;
const MIN_PAR_ACT_NT: usize = 2048;
const MIN_TASK_ACT_NT: usize = 1024;
/// Fallback position thresholds when bitmasks are absent (JC / unmasked inputs).
const MIN_PAR_POS_LK_AA: usize = 2048;
const MIN_TASK_POS_LK_AA: usize = 1024;
const MIN_PAR_POS_POST_AA: usize = 2048;
const MIN_TASK_POS_POST_AA: usize = 1024;
const MIN_PAR_POS_NT: usize = 4096;
const MIN_TASK_POS_NT: usize = 1024;

thread_local! {
    static OFFS_BUF: RefCell<Vec<[usize; 3]>> = const { RefCell::new(Vec::new()) };
    static TASK_SPANS: RefCell<Vec<(usize, usize, [usize; 3])>> = const { RefCell::new(Vec::new()) };
    static LK_MASK: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe fn at(&self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

thread_local! {
    static AA_MATS: RefCell<Option<(usize, u64, Arc<AaMats>)>> = const { RefCell::new(None) };
}

fn tm_key(t: &TransMat) -> (usize, u64) {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in [t.code_freq[0][0], t.code_freq[7][3], t.eigeninv[19][19], t.eigeninv[3][11], t.statinv[5], t.eigenval[13]] {
        h = (h ^ v.to_bits()).wrapping_mul(0x100000001b3);
    }
    (t as *const TransMat as usize, h)
}

/// Pre-transposed protein matrices for this transition matrix (cached per thread).
pub fn aa_mats(t: &TransMat) -> Arc<AaMats> {
    let (addr, h) = tm_key(t);
    AA_MATS.with(|c| {
        let mut c = c.borrow_mut();
        if let Some((a, hh, m)) = c.as_ref() {
            if *a == addr && *hh == h {
                return m.clone();
            }
        }
        let m = Arc::new(AaMats::new(t));
        *c = Some((addr, h, m.clone()));
        m
    })
}

#[inline(always)]
fn has_vec(w: f64, c: u8) -> bool {
    w > 0.0 && c == NOCODE
}

/// Splits positions 0..np into contiguous ranges and runs
/// `job(start, end, [iv1, iv2, ivout])` on each (in parallel when worthwhile),
/// where iv1/iv2/ivout are the vector indices of p1, p2 and the output profile
/// at `start`; `out_vec(w1, c1, w2, c2)` says whether a position produces an
/// output vector. Each job returns how many output vectors it wrote; the total
/// is returned.
fn drive<F, J>(p1: &Profile, p2: &Profile, np: usize, min_par: usize, min_task: usize, out_vec: F, job: J) -> usize
where
    F: Fn(f64, u8, f64, u8) -> bool + Sync,
    J: Fn(usize, usize, [usize; 3]) -> usize + Sync,
{
    let nt = pool::avail_threads();
    if np < min_par || nt <= 1 {
        return job(0, np, [0, 0, 0]);
    }
    let n_tasks = nt.min(np / min_task).max(1);
    if n_tasks <= 1 {
        return job(0, np, [0, 0, 0]);
    }
    let len = (np + n_tasks - 1) / n_tasks;
    let mut offs = OFFS_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    offs.clear();
    offs.reserve(n_tasks + 1);
    let (mut a, mut b, mut o) = (0usize, 0usize, 0usize);
    let (w1, c1, w2, c2) = (&p1.weights[..np], &p1.codes[..np], &p2.weights[..np], &p2.codes[..np]);
    for t in 0..n_tasks {
        offs.push([a, b, o]);
        for i in t * len..((t + 1) * len).min(np) {
            a += has_vec(w1[i], c1[i]) as usize;
            b += has_vec(w2[i], c2[i]) as usize;
            o += out_vec(w1[i], c1[i], w2[i], c2[i]) as usize;
        }
    }
    offs.push([a, b, o]);
    assert!(a == p1.n_vectors as usize && b == p2.n_vectors as usize);
    pool::global().run(n_tasks, &|t| {
        let start = t * len;
        let end = ((t + 1) * len).min(np);
        if start < end {
            let n = job(start, end, offs[t]);
            debug_assert!(n == offs[t + 1][2] - offs[t][2]);
        }
    });
    let total = offs[n_tasks][2];
    OFFS_BUF.with(|b| *b.borrow_mut() = offs);
    total
}

/// Bitmask-driven splitter: partitions 64-position words by equal active-site count
/// so every chunk start is 64-aligned and prefix vector offsets are O(np/64) popcounts.
fn drive_masked<J>(p1: &Profile, p2: &Profile, out_mask: &[u64], np: usize, n_out: usize,
                   min_par_act: usize, min_task_act: usize, job: J) -> usize
where
    J: Fn(usize, usize, [usize; 3]) -> usize + Sync,
{
    let nt = pool::avail_threads();
    if n_out < min_par_act || nt <= 1 {
        return job(0, np, [0, 0, 0]);
    }
    let n_tasks = nt.min(n_out / min_task_act).max(1);
    if n_tasks <= 1 {
        return job(0, np, [0, 0, 0]);
    }
    let nw = out_mask.len();
    let target = (n_out + n_tasks - 1) / n_tasks;
    let mut spans = TASK_SPANS.with(|b| std::mem::take(&mut *b.borrow_mut()));
    spans.clear();
    let (mut a, mut b, mut o) = (0usize, 0usize, 0usize);
    let mut w_start = 0usize;
    let mut task_iv = [0usize; 3];
    let mut task_o = 0usize;
    for w in 0..nw {
        let ao = p1.vec_mask[w].count_ones() as usize;
        let bo = p2.vec_mask[w].count_ones() as usize;
        let oo = out_mask[w].count_ones() as usize;
        a += ao;
        b += bo;
        o += oo;
        task_o += oo;
        let is_last = w + 1 == nw;
        if is_last || (task_o >= target && spans.len() + 1 < n_tasks) {
            let start = w_start << 6;
            let end = ((w + 1) << 6).min(np);
            if start < end {
                spans.push((start, end, task_iv));
            }
            w_start = w + 1;
            task_iv = [a, b, o];
            task_o = 0;
        }
    }
    assert!(a == p1.n_vectors as usize && b == p2.n_vectors as usize && o == n_out);
    let n_run = spans.len();
    if n_run <= 1 {
        TASK_SPANS.with(|b| *b.borrow_mut() = spans);
        return job(0, np, [0, 0, 0]);
    }
    pool::global().run(n_run, &|t| {
        let (start, end, iv) = spans[t];
        let _ = job(start, end, iv);
    });
    TASK_SPANS.with(|b| *b.borrow_mut() = spans);
    n_out
}

#[inline(always)]
fn not_gapgap(w1: f64, c1: u8, w2: f64, c2: u8) -> bool {
    !((c1 == NOCODE) & (c2 == NOCODE) & (w1 == 0.0) & (w2 == 0.0))
}

/// Output vector buffer of exactly the size the output profile needs (positions where
/// `out_vec` holds): one allocation per profile and no shrinking, which kept freed tails
/// as heap holes (up to ~2x upstream peak RSS).
fn out_buffer<F>(p1: &Profile, p2: &Profile, np: usize, nc: usize, out_vec: F) -> Vec<f64>
where
    F: Fn(f64, u8, f64, u8) -> bool,
{
    let (w1, c1, w2, c2) = (&p1.weights[..np], &p1.codes[..np], &p2.weights[..np], &p2.codes[..np]);
    let mut n = 0usize;
    for i in 0..np {
        n += out_vec(w1[i], c1[i], w2[i], c2[i]) as usize;
    }
    let mut v: Vec<f64> = Vec::with_capacity(n * nc);
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe { v.set_len(n * nc) }; /* every entry is written by the job */
    v
}

/// Checks that the job wrote exactly the vectors the buffer was sized for.
fn exact(v: Vec<f64>, n: usize) -> Vec<f64> {
    assert!(v.len() == n, "output vectors {} != buffer {}", n, v.len());
    v
}

/* ------------------------------------------------------------------------- */
/* PosteriorProfile with a 20-state transition matrix (exactML)              */
/* ------------------------------------------------------------------------- */
pub fn posterior_profile_aa(p1: &Profile, p2: &Profile, len1: f64, len2: f64, tm: &TransMat, rates: &Rates,
                            n_pos: i32, n_constraints: i32, expeigen1: &[f64], expeigen2: &[f64]) -> ProfileRef {
    let np = n_pos as usize;
    let nw = Profile::mask_words(np);
    let use_mask = p1.active_mask.len() == nw
        && p2.active_mask.len() == nw
        && p1.vec_mask.len() == nw
        && p2.vec_mask.len() == nw;
    let mats = aa_mats(tm);
    let (mut out_weights, mut out_codes, mut out_vectors, out_active, n_act) = if use_mask {
        let mut am = MaskBits::zeroed(nw);
        let mut n_act = 0usize;
        for w in 0..nw {
            let m = p1.active_mask[w] | p2.active_mask[w];
            am[w] = m;
            n_act += m.count_ones() as usize;
        }
        let (w, c, v) = Profile::take_recycled_bufs(np, n_act * 20, 0.0);
        (w, c, v, am, n_act)
    } else {
        (vec![1.0; np], vec![NOCODE; np], out_buffer(p1, p2, np, 20, not_gapgap), MaskBits::empty(), 0)
    };
    let args = kernels::PostMatArgs {
        w1: p1.weights.as_ptr(),
        w2: p2.weights.as_ptr(),
        c1: p1.codes.as_ptr(),
        c2: p2.codes.as_ptr(),
        v1: p1.vectors.as_ptr(),
        v2: p2.vectors.as_ptr(),
        wo: out_weights.as_mut_ptr(),
        co: out_codes.as_mut_ptr(),
        vo: out_vectors.as_mut_ptr(),
        ratecat: rates.ratecat.as_ptr(),
        expeigen1: expeigen1.as_ptr(),
        expeigen2: expeigen2.as_ptr(),
        code_freq: tm.code_freq.as_ptr() as *const f64,
        statinv: mats.statinv.as_ptr(),
        eigeninv_t: std::ptr::null(),
        cf_t: mats.cf_t.as_ptr(),
        ei_t: mats.ei_t.as_ptr(),
        tol: F_POST_TOTAL_TOLERANCE,
        act1: if use_mask { p1.active_mask.as_ptr() } else { std::ptr::null() },
        act2: if use_mask { p2.active_mask.as_ptr() } else { std::ptr::null() },
        vec1: if use_mask { p1.vec_mask.as_ptr() } else { std::ptr::null() },
        vec2: if use_mask { p2.vec_mask.as_ptr() } else { std::ptr::null() },
    };
    let args_ref = SyncPtr(&args as *const kernels::PostMatArgs as *mut kernels::PostMatArgs);
    let fail = std::sync::atomic::AtomicUsize::new(usize::MAX);
    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let mut g = unsafe { std::ptr::read(args_ref.at(0)) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.v1 = unsafe { g.v1.add(iv[0] * 20) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.v2 = unsafe { g.v2.add(iv[1] * 20) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.vo = unsafe { g.vo.add(iv[2] * 20) };
        let mut used = [0i64; 3];
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let rc = unsafe { kernels::ft_post_aa_range(&g, start as i32, end as i32, used.as_mut_ptr()) };
        if rc != 0 {
            fail.fetch_min((rc - 1) as usize, std::sync::atomic::Ordering::Relaxed);
        }
        used[2] as usize
    };
    let n_vec_out = if use_mask {
        drive_masked(p1, p2, &out_active, np, n_act, MIN_PAR_ACT_POST_AA, MIN_TASK_ACT_POST_AA, job)
    } else {
        drive(p1, p2, np, MIN_PAR_POS_POST_AA, MIN_TASK_POS_POST_AA, not_gapgap, job)
    };
    let out_vectors = exact(out_vectors, n_vec_out * 20);
    let f = fail.load(std::sync::atomic::Ordering::Relaxed);
    assert!(f == usize::MAX, "fPostTot > fPostTotalTolerance (position {})", f);
    counters::add(&counters::N_AA_POSTERIOR_EXACT, n_vec_out as i64);

    let mut n_on = Vec::new();
    let mut n_off = Vec::new();
    if n_constraints > 0 {
        n_on = (0..n_constraints as usize).map(|i| p1.n_on[i] + p2.n_on[i]).collect();
        n_off = (0..n_constraints as usize).map(|i| p1.n_off[i] + p2.n_off[i]).collect();
    }
    counters::add(&counters::N_PROFILE_FREQ_ALLOC, n_vec_out as i64);
    counters::add(&counters::N_PROFILE_FREQ_AVOID, (np - n_vec_out) as i64);
    counters::inc(&counters::N_POSTERIOR_COMPUTE);
    let mut p = Profile {
        weights: out_weights,
        codes: out_codes,
        vectors: out_vectors,
        n_vectors: n_vec_out as i32,
        code_dist: Vec::new(),
        n_on,
        n_off,
        vec_mask: if use_mask { out_active.clone() } else { MaskBits::empty() },
        active_mask: out_active,
        codes_all_nocode: true,
        id: next_profile_id(),
        avg_src: None,
        post_src: Some((p1.id, p2.id, len1.to_bits(), len2.to_bits(), crate::ml::post_sig(tm, rates))),
    };
    if !use_mask {
        p.rebuild_masks();
    }
    Arc::new(p)
}

/* ------------------------------------------------------------------------- */
/* PairLogLk with a transition matrix (4 or 20 states)                        */
/* ------------------------------------------------------------------------- */
/// Sequential underflow-safe product of per-position likelihoods (upstream order).
#[inline]
fn fold_lk(lks: &[f64], skip_upper: bool) -> f64 {
    let mut lk = 1.0f64;
    let mut loglk = 0.0f64;
    for &l in lks {
        if l.is_nan() {
            continue; /* skipped (gap vs gap) position */
        }
        assert!(l > 0.0, "lkAB > 0");
        lk *= l;
        while lk < LK_UNDERFLOW {
            lk *= LK_UNDERFLOW_INV;
            loglk -= LOG_LK_UNDERFLOW;
        }
        if !skip_upper {
            while lk > LK_UNDERFLOW_INV {
                lk *= LK_UNDERFLOW;
                loglk += LOG_LK_UNDERFLOW;
            }
        }
    }
    loglk + lk.ln()
}

thread_local! {
    static LK_BUF: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

pub fn pair_log_lk_mat(p_a: &Profile, p_b: &Profile, n_pos: i32, tm: &TransMat, rates: &Rates,
                       expeigen_rates: &[f64], site_likelihoods: Option<&mut [f64]>) -> f64 {
    let nc = opts().n_codes;
    let np = n_pos as usize;
    let nw = Profile::mask_words(np);
    let use_mask = p_a.active_mask.len() == nw
        && p_b.active_mask.len() == nw
        && p_a.vec_mask.len() == nw
        && p_b.vec_mask.len() == nw;
    let site_ptr = site_likelihoods.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
    assert!(rates.ratecat.len() >= np && p_a.weights.len() >= np && p_b.weights.len() >= np);
    let args = kernels::LkArgs {
        nc: nc as i32,
        wa: p_a.weights.as_ptr(),
        wb: p_b.weights.as_ptr(),
        ca: p_a.codes.as_ptr(),
        cb: p_b.codes.as_ptr(),
        va: p_a.vectors.as_ptr(),
        vb: p_b.vectors.as_ptr(),
        code_freq: tm.code_freq.as_ptr() as *const f64,
        expeigen: expeigen_rates.as_ptr(),
        ratecat: rates.ratecat.as_ptr(),
        act_a: if use_mask { p_a.active_mask.as_ptr() } else { std::ptr::null() },
        act_b: if use_mask { p_b.active_mask.as_ptr() } else { std::ptr::null() },
        vec_a: if use_mask { p_a.vec_mask.as_ptr() } else { std::ptr::null() },
        vec_b: if use_mask { p_b.vec_mask.as_ptr() } else { std::ptr::null() },
    };
    let (min_par, min_task) = if nc == MAXCODES {
        if use_mask { (MIN_PAR_ACT_LK_AA, MIN_TASK_ACT_LK_AA) } else { (MIN_PAR_POS_LK_AA, MIN_TASK_POS_LK_AA) }
    } else if use_mask {
        (MIN_PAR_ACT_NT, MIN_TASK_ACT_NT)
    } else {
        (MIN_PAR_POS_NT, MIN_TASK_POS_NT)
    };
    if np < min_par || pool::avail_threads() <= 1 {
        let mut used = 0i64;
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let r = unsafe { kernels::ft_lk_mat_serial(&args, 0, np as i32, site_ptr, &mut used) };
        assert!(!r.is_nan(), "lkAB > 0");
        assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
        counters::inc(&counters::N_LK_COMPUTE);
        return r;
    }
    if use_mask {
        let mut mask = LK_MASK.with(|b| std::mem::take(&mut *b.borrow_mut()));
        mask.clear();
        mask.reserve(nw);
        let mut n_act = 0usize;
        for w in 0..nw {
            let m = p_a.active_mask[w] | p_b.active_mask[w];
            mask.push(m);
            n_act += m.count_ones() as usize;
        }
        if n_act < min_par {
            LK_MASK.with(|b| *b.borrow_mut() = mask);
            let mut used = 0i64;
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let r = unsafe { kernels::ft_lk_mat_serial(&args, 0, np as i32, site_ptr, &mut used) };
            assert!(!r.is_nan(), "lkAB > 0");
            assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
            counters::inc(&counters::N_LK_COMPUTE);
            return r;
        }
        let mut buf = LK_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
        buf.clear();
        buf.reserve(n_act);
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { buf.set_len(n_act) };
        let pl = SyncPtr(buf.as_mut_ptr());
        let ps = SyncPtr(site_ptr);
        let args_ref = SyncPtr(&args as *const kernels::LkArgs as *mut kernels::LkArgs);
        let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let mut g = unsafe { std::ptr::read(args_ref.at(0)) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            g.va = unsafe { g.va.add(iv[0] * nc) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            g.vb = unsafe { g.vb.add(iv[1] * nc) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let used = unsafe { kernels::ft_lk_mat_range(&g, start as i32, end as i32, pl.at(iv[2]), ps.at(0)) };
            if start == 0 && end == np {
                assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
            }
            0
        };
        drive_masked(p_a, p_b, &mask, np, n_act, min_par, min_task, job);
        let r = fold_lk(&buf[..n_act], false);
        LK_BUF.with(|b| *b.borrow_mut() = buf);
        LK_MASK.with(|b| *b.borrow_mut() = mask);
        counters::inc(&counters::N_LK_COMPUTE);
        return r;
    }
    let mut buf = LK_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    buf.clear();
    buf.reserve(np);
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe { buf.set_len(np) }; /* every slot is written by the kernel */
    let pl = SyncPtr(buf.as_mut_ptr());
    let ps = SyncPtr(site_ptr);
    let args_ref = SyncPtr(&args as *const kernels::LkArgs as *mut kernels::LkArgs);
    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let mut g = unsafe { std::ptr::read(args_ref.at(0)) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.va = unsafe { g.va.add(iv[0] * nc) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.vb = unsafe { g.vb.add(iv[1] * nc) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let used = unsafe { kernels::ft_lk_mat_range(&g, start as i32, end as i32, pl.at(0), ps.at(0)) };
        if start == 0 && end == np {
            assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
        }
        0
    };
    drive(p_a, p_b, np, min_par, min_task, |_, _, _, _| false, job);
    let r = fold_lk(&buf, false);
    LK_BUF.with(|b| *b.borrow_mut() = buf);
    counters::inc(&counters::N_LK_COMPUTE);
    r
}

/* ------------------------------------------------------------------------- */
/* PairLogLk, Jukes-Cantor (no transition matrix, 4 states)                   */
/* ------------------------------------------------------------------------- */
pub fn pair_log_lk_jc(p_a: &Profile, p_b: &Profile, n_pos: i32, rates: &Rates, p_same: &[f64], p_diff: &[f64],
                      site_likelihoods: Option<&mut [f64]>) -> f64 {
    let np = n_pos as usize;
    let site_ptr = site_likelihoods.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
    assert!(rates.ratecat.len() >= np && p_a.weights.len() >= np && p_b.weights.len() >= np);
    let args = kernels::JcArgs {
        wa: p_a.weights.as_ptr(),
        wb: p_b.weights.as_ptr(),
        ca: p_a.codes.as_ptr(),
        cb: p_b.codes.as_ptr(),
        va: p_a.vectors.as_ptr(),
        vb: p_b.vectors.as_ptr(),
        psame: p_same.as_ptr(),
        pdiff: p_diff.as_ptr(),
        ratecat: rates.ratecat.as_ptr(),
    };
    if np < MIN_PAR_POS_NT || pool::avail_threads() <= 1 {
        let mut used = 0i64;
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let r = unsafe { kernels::ft_lk_jc_serial(&args, 0, np as i32, site_ptr, &mut used) };
        assert!(!r.is_nan(), "lkAB > 0");
        assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
        counters::inc(&counters::N_LK_COMPUTE);
        return r;
    }
    let mut buf = LK_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    buf.clear();
    buf.reserve(np);
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe { buf.set_len(np) }; /* every slot is written below */
    let pl = SyncPtr(buf.as_mut_ptr());
    let ps = SyncPtr(site_ptr);
    let args_ref = SyncPtr(&args as *const kernels::JcArgs as *mut kernels::JcArgs);
    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let mut g = unsafe { std::ptr::read(args_ref.at(0)) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.va = unsafe { g.va.add(iv[0] * 4) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.vb = unsafe { g.vb.add(iv[1] * 4) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let used = unsafe { kernels::ft_lk_jc_range(&g, start as i32, end as i32, pl.at(0), ps.at(0)) };
        if start == 0 && end == np {
            assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
        }
        0
    };
    drive(p_a, p_b, np, MIN_PAR_POS_NT, MIN_TASK_POS_NT, |_, _, _, _| false, job);
    let r = fold_lk(&buf, true);
    LK_BUF.with(|b| *b.borrow_mut() = buf);
    counters::inc(&counters::N_LK_COMPUTE);
    r
}

/* ------------------------------------------------------------------------- */
/* PosteriorProfile with a 4-state transition matrix (GTR)                    */
/* ------------------------------------------------------------------------- */
pub fn posterior_profile_nt_mat(p1: &Profile, p2: &Profile, len1: f64, len2: f64, tm: &TransMat, rates: &Rates,
                                n_pos: i32, n_constraints: i32, expeigen1: &[f64], expeigen2: &[f64]) -> ProfileRef {
    let np = n_pos as usize;
    let nw = Profile::mask_words(np);
    let use_mask = p1.active_mask.len() == nw
        && p2.active_mask.len() == nw
        && p1.vec_mask.len() == nw
        && p2.vec_mask.len() == nw;
    let (mut out_weights, mut out_codes, mut out_vectors, out_active, n_act) = if use_mask {
        let mut am = MaskBits::zeroed(nw);
        let mut n_act = 0usize;
        for w in 0..nw {
            let m = p1.active_mask[w] | p2.active_mask[w];
            am[w] = m;
            n_act += m.count_ones() as usize;
        }
        let (w, c, v) = Profile::take_recycled_bufs(np, n_act * 4, 0.0);
        (w, c, v, am, n_act)
    } else {
        (vec![1.0; np], vec![NOCODE; np], out_buffer(p1, p2, np, 4, not_gapgap), MaskBits::empty(), 0)
    };
    let args = kernels::PostMatArgs {
        w1: p1.weights.as_ptr(),
        w2: p2.weights.as_ptr(),
        c1: p1.codes.as_ptr(),
        c2: p2.codes.as_ptr(),
        v1: p1.vectors.as_ptr(),
        v2: p2.vectors.as_ptr(),
        wo: out_weights.as_mut_ptr(),
        co: out_codes.as_mut_ptr(),
        vo: out_vectors.as_mut_ptr(),
        ratecat: rates.ratecat.as_ptr(),
        expeigen1: expeigen1.as_ptr(),
        expeigen2: expeigen2.as_ptr(),
        code_freq: tm.code_freq.as_ptr() as *const f64,
        statinv: tm.statinv.as_ptr(),
        eigeninv_t: tm.eigeninv_t.as_ptr() as *const f64,
        cf_t: std::ptr::null(),
        ei_t: std::ptr::null(),
        tol: F_POST_TOTAL_TOLERANCE,
        act1: if use_mask { p1.active_mask.as_ptr() } else { std::ptr::null() },
        act2: if use_mask { p2.active_mask.as_ptr() } else { std::ptr::null() },
        vec1: if use_mask { p1.vec_mask.as_ptr() } else { std::ptr::null() },
        vec2: if use_mask { p2.vec_mask.as_ptr() } else { std::ptr::null() },
    };
    let args_ref = SyncPtr(&args as *const kernels::PostMatArgs as *mut kernels::PostMatArgs);
    let fail = std::sync::atomic::AtomicUsize::new(usize::MAX);
    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let mut g = unsafe { std::ptr::read(args_ref.at(0)) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.v1 = unsafe { g.v1.add(iv[0] * 4) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.v2 = unsafe { g.v2.add(iv[1] * 4) };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        g.vo = unsafe { g.vo.add(iv[2] * 4) };
        let mut used = [0i64; 3];
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let rc = unsafe { kernels::ft_post_nt_mat_range(&g, start as i32, end as i32, used.as_mut_ptr()) };
        if rc != 0 {
            fail.fetch_min((rc - 1) as usize, std::sync::atomic::Ordering::Relaxed);
        }
        used[2] as usize
    };
    let n_vec_out = if use_mask {
        drive_masked(p1, p2, &out_active, np, n_act, MIN_PAR_ACT_NT, MIN_TASK_ACT_NT, job)
    } else {
        drive(p1, p2, np, MIN_PAR_POS_NT, MIN_TASK_POS_NT, not_gapgap, job)
    };
    let f = fail.load(std::sync::atomic::Ordering::Relaxed);
    assert!(f == usize::MAX, "fPostTot > fPostTotalTolerance (position {})", f);
    let out_vectors = exact(out_vectors, n_vec_out * 4);
    let masks = if use_mask {
        let vm = out_active.clone();
        Some((out_active, vm))
    } else {
        None
    };
    let post_src = Some((p1.id, p2.id, len1.to_bits(), len2.to_bits(), crate::ml::post_sig(tm, rates)));
    finish_profile(p1, p2, np, n_constraints, out_codes, out_weights, out_vectors, n_vec_out, masks, post_src)
}

fn finish_profile(p1: &Profile, p2: &Profile, np: usize, n_constraints: i32, codes: Vec<u8>, weights: Vec<f64>,
                  vectors: Vec<f64>, n_vec: usize, masks: Option<(MaskBits, MaskBits)>,
                  post_src: Option<(u64, u64, u64, u64, u64)>) -> ProfileRef {
    let mut n_on = Vec::new();
    let mut n_off = Vec::new();
    if n_constraints > 0 {
        n_on = (0..n_constraints as usize).map(|i| p1.n_on[i] + p2.n_on[i]).collect();
        n_off = (0..n_constraints as usize).map(|i| p1.n_off[i] + p2.n_off[i]).collect();
    }
    counters::add(&counters::N_PROFILE_FREQ_ALLOC, n_vec as i64);
    counters::add(&counters::N_PROFILE_FREQ_AVOID, (np - n_vec) as i64);
    counters::inc(&counters::N_POSTERIOR_COMPUTE);
    let (active_mask, vec_mask, need_rebuild, all_nocode) = match masks {
        Some((a, v)) => (a, v, false, true),
        None => (MaskBits::empty(), MaskBits::empty(), true, false),
    };
    let mut p = Profile {
        weights,
        codes,
        vectors,
        n_vectors: n_vec as i32,
        code_dist: Vec::new(),
        n_on,
        n_off,
        active_mask,
        vec_mask,
        codes_all_nocode: all_nocode,
        id: next_profile_id(),
        avg_src: None,
        post_src,
    };
    if need_rebuild {
        p.rebuild_masks();
    }
    Arc::new(p)
}

/* ------------------------------------------------------------------------- */
/* PosteriorProfile, Jukes-Cantor                                             */
/* ------------------------------------------------------------------------- */
pub fn posterior_profile_jc(p1: &Profile, p2: &Profile, rates: &Rates, n_pos: i32, n_constraints: i32,
                            p_same1: &[f64], p_diff1: &[f64], p_same2: &[f64], p_diff2: &[f64]) -> ProfileRef {
    let np = n_pos as usize;
    let verbose = opts().verbose;
    let mut out_codes: Vec<u8> = vec![NOCODE; np];
    let mut out_weights: Vec<f64> = vec![1.0; np];
    /* a vector is produced unless both inputs are simple and (gap or same code) */
    let out_vec = |w1: f64, c1: u8, w2: f64, c2: u8| -> bool {
        let simple = !has_vec(w1, c1) & !has_vec(w2, c2) & ((c1 == NOCODE) | (c2 == NOCODE) | (c1 == c2));
        !simple
    };
    let mut out_vectors: Vec<f64> = out_buffer(p1, p2, np, 4, out_vec);
    if verbose <= 1 {
        let args = kernels::PostJcArgs {
            w1: p1.weights.as_ptr(),
            w2: p2.weights.as_ptr(),
            c1: p1.codes.as_ptr(),
            c2: p2.codes.as_ptr(),
            v1: p1.vectors.as_ptr(),
            v2: p2.vectors.as_ptr(),
            wo: out_weights.as_mut_ptr(),
            co: out_codes.as_mut_ptr(),
            vo: out_vectors.as_mut_ptr(),
            ratecat: rates.ratecat.as_ptr(),
            psame1: p_same1.as_ptr(),
            pdiff1: p_diff1.as_ptr(),
            psame2: p_same2.as_ptr(),
            pdiff2: p_diff2.as_ptr(),
        };
        let args_ref = SyncPtr(&args as *const kernels::PostJcArgs as *mut kernels::PostJcArgs);
        let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let mut g = unsafe { std::ptr::read(args_ref.at(0)) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            g.v1 = unsafe { g.v1.add(iv[0] * 4) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            g.v2 = unsafe { g.v2.add(iv[1] * 4) };
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            g.vo = unsafe { g.vo.add(iv[2] * 4) };
            let mut used = [0i64; 3];
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { kernels::ft_post_jc_range(&g, start as i32, end as i32, used.as_mut_ptr()) };
            used[2] as usize
        };
        let n_vec_out = drive(p1, p2, np, MIN_PAR_POS_NT, MIN_TASK_POS_NT, out_vec, job);
        let out_vectors = exact(out_vectors, n_vec_out * 4);
        return finish_profile(p1, p2, np, n_constraints, out_codes, out_weights, out_vectors, n_vec_out, None, None);
    }
    let pc = SyncPtr(out_codes.as_mut_ptr());
    let pw = SyncPtr(out_weights.as_mut_ptr());
    let pv = SyncPtr(out_vectors.as_mut_ptr());
    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        let [mut iv1, mut iv2, mut ivo] = iv;
        let ivo_start = ivo;
        let mut mix1 = [0.0f64; 4];
        let mut mix2 = [0.0f64; 4];
        for i in start..end {
            let i_rate = rates.ratecat[i] as usize;
            let (w1, w2) = (p1.weights[i], p2.weights[i]);
            let (code1, code2) = (p1.codes[i], p2.codes[i]);
            let mut f1: Option<&[f64]> = if has_vec(w1, code1) {
                let s = &p1.vectors[iv1 * 4..iv1 * 4 + 4];
                iv1 += 1;
                Some(s)
            } else {
                None
            };
            let mut f2: Option<&[f64]> = if has_vec(w2, code2) {
                let s = &p2.vectors[iv2 * 4..iv2 * 4 + 4];
                iv2 += 1;
                Some(s)
            } else {
                None
            };
            if f1.is_none() && f2.is_none() {
                if code1 == NOCODE && code2 == NOCODE {
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    unsafe {
                        *pc.at(i) = NOCODE;
                        *pw.at(i) = 0.0;
                    }
                    continue;
                } else if code1 == NOCODE {
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    unsafe {
                        *pc.at(i) = code2;
                        *pw.at(i) = w2 * (p_same2[i_rate] - p_diff2[i_rate]);
                    }
                    continue;
                } else if code2 == NOCODE {
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    unsafe {
                        *pc.at(i) = code1;
                        *pw.at(i) = w1 * (p_same1[i_rate] - p_diff1[i_rate]);
                    }
                    continue;
                } else if code1 == code2 {
                    let f12code = (w1 * p_same1[i_rate] + (1.0 - w1) * 0.25) * (w2 * p_same2[i_rate] + (1.0 - w2) * 0.25);
                    let f12other = (w1 * p_diff1[i_rate] + (1.0 - w1) * 0.25) * (w2 * p_diff2[i_rate] + (1.0 - w2) * 0.25);
                    let pcode = f12code / (f12code + 3.0 * f12other);
                    let mut w = (pcode - 0.25) * 4.0 / 3.0;
                    if w < 1e-6 {
                        if verbose > 1 {
                            eprintln!(
                                "Replaced weight {:.6} with {:.6} from w1 {:.6} w2 {:.6} PSame {:.6} {:.6} f12code {:.6} f12other {:.6}",
                                w, 1e-6, w1, w2, p_same1[i_rate], p_same2[i_rate], f12code, f12other
                            );
                        }
                        w = 1e-6;
                    }
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    unsafe {
                        *pc.at(i) = code1;
                        *pw.at(i) = w;
                    }
                    continue;
                }
            }
            if f1.is_none() {
                for j in 0..4 {
                    mix1[j] = (1.0 - w1) * 0.25;
                }
                if code1 != NOCODE {
                    mix1[code1 as usize] += w1;
                }
                f1 = Some(&mix1);
            }
            if f2.is_none() {
                for j in 0..4 {
                    mix2[j] = (1.0 - w2) * 0.25;
                }
                if code2 != NOCODE {
                    mix2[code2 as usize] += w2;
                }
                f2 = Some(&mix2);
            }
            let (f1, f2) = (f1.unwrap(), f2.unwrap());
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe {
                *pc.at(i) = NOCODE;
                *pw.at(i) = 1.0;
            }
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let f = unsafe { std::slice::from_raw_parts_mut(pv.at(ivo * 4), 4) };
            ivo += 1;
            let mut lk_ab = 0.0f64;
            for j in 0..4 {
                f[j] = (f1[j] * p_same1[i_rate] + (1.0 - f1[j]) * p_diff1[i_rate])
                    * (f2[j] * p_same2[i_rate] + (1.0 - f2[j]) * p_diff2[i_rate]);
                lk_ab += f[j];
            }
            let lk_ab_inv = 1.0 / lk_ab;
            for j in 0..4 {
                f[j] *= lk_ab_inv;
            }
        }
        ivo - ivo_start
    };
    let n_vec_out = drive(p1, p2, np, MIN_PAR_POS_NT, MIN_TASK_POS_NT, out_vec, job);
    let out_vectors = exact(out_vectors, n_vec_out * 4);
    finish_profile(p1, p2, np, n_constraints, out_codes, out_weights, out_vectors, n_vec_out, None, None)
}

/* ------------------------------------------------------------------------- */
/* PreparedPair: pre-transposed 4-site SoA cache for repeated Brent evals    */
/* ------------------------------------------------------------------------- */
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Align64([f64; 8]);

pub struct PreparedPair {
    ab_same: Vec<Align64>,
    idx_same: Vec<i32>,
    ab_mix: Vec<Align64>,
    rate_mix: Vec<u8>,
    idx_mix: Vec<i32>,
    lkb: Vec<f64>,
    scratch_mix: Vec<f64>,
    scratch_ptrs: Vec<*const f64>,
    scratch_meta: Vec<i32>,
    data: kernels::LkPrepData,
}

impl Default for PreparedPair {
    fn default() -> Self {
        PreparedPair {
            ab_same: Vec::new(),
            idx_same: Vec::new(),
            ab_mix: Vec::new(),
            rate_mix: Vec::new(),
            idx_mix: Vec::new(),
            lkb: Vec::new(),
            scratch_mix: Vec::new(),
            scratch_ptrs: Vec::new(),
            scratch_meta: Vec::new(),
            data: kernels::LkPrepData {
                nc: 0,
                nr: 0,
                n_act: 0,
                used_rates_mask: 0,
                rate_blk_off: [0; 21],
                n_same_blks: 0,
                n_mix_blks: 0,
                n_tail: 0,
                ab_same: std::ptr::null_mut(),
                idx_same: std::ptr::null_mut(),
                ab_mix: std::ptr::null_mut(),
                rate_mix: std::ptr::null_mut(),
                idx_mix: std::ptr::null_mut(),
                tail_a: [0.0; 60],
                tail_b: [0.0; 60],
                tail_rate: [0; 4],
                tail_idx: [0; 4],
                lkb: std::ptr::null_mut(),
            },
        }
    }
}

thread_local! {
    static PREP_PAIR: RefCell<PreparedPair> = RefCell::new(PreparedPair::default());
}

impl PreparedPair {
    #[inline(always)]
    pub fn used_rates_mask(&self) -> u32 {
        self.data.used_rates_mask
    }

    #[inline]
    pub fn eval(&mut self, expeigen: &[f64]) -> f64 {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let r = unsafe { kernels::ft_lk_prep_eval(&self.data, expeigen.as_ptr()) };
        assert!(!r.is_nan(), "lkAB > 0");
        counters::inc(&counters::N_LK_COMPUTE);
        r
    }

    #[inline]
    pub fn release(self) {
        PREP_PAIR.with(|b| *b.borrow_mut() = self);
    }
}

/// Prepare a `(p_a, p_b)` pair for repeated Brent evaluations of `pair_log_lk`.
/// Returns `None` if parallel evaluation or fallback should be used instead.
pub fn try_prepare_pair_mat(p_a: &Profile, p_b: &Profile, n_pos: i32, tm: &TransMat, rates: &Rates) -> Option<PreparedPair> {
    let nc = opts().n_codes;
    let nr = rates.n_rate_categories as usize;
    if (nc != MAXCODES && nc != 4) || nr == 0 || nr > N_DEFAULT_RATE_CATS as usize {
        return None;
    }
    let np = n_pos as usize;
    let nw = Profile::mask_words(np);
    if p_a.active_mask.len() != nw || p_b.active_mask.len() != nw || p_a.vec_mask.len() != nw || p_b.vec_mask.len() != nw {
        return None;
    }
    let min_par = if nc == MAXCODES { MIN_PAR_ACT_LK_AA } else { MIN_PAR_ACT_NT };
    let mut n_act = 0usize;
    for w in 0..nw {
        n_act += (p_a.active_mask[w] | p_b.active_mask[w]).count_ones() as usize;
    }
    if n_act >= min_par && pool::avail_threads() > 1 {
        return None;
    }
    let mut prep = PREP_PAIR.with(|b| std::mem::take(&mut *b.borrow_mut()));
    let max_same_blks = (n_act >> 2).max(1);
    let need_same = max_same_blks * nc;
    if prep.ab_same.len() < need_same {
        prep.ab_same.resize(need_same, Align64([0.0; 8]));
    }
    if prep.idx_same.len() < max_same_blks * 4 {
        prep.idx_same.resize(max_same_blks * 4, 0);
    }
    let need_mix = 16 * nc;
    if prep.ab_mix.len() < need_mix {
        prep.ab_mix.resize(need_mix, Align64([0.0; 8]));
    }
    if prep.rate_mix.len() < 64 {
        prep.rate_mix.resize(64, 0);
    }
    if prep.idx_mix.len() < 64 {
        prep.idx_mix.resize(64, 0);
    }
    if prep.lkb.len() < n_act.max(1) {
        prep.lkb.resize(n_act.max(1), 0.0);
    }
    let need_smix = (2 * n_act * nc).max(1);
    if prep.scratch_mix.len() < need_smix {
        prep.scratch_mix.resize(need_smix, 0.0);
    }
    let need_ptrs = (2 * np).max(2);
    if prep.scratch_ptrs.len() < need_ptrs {
        prep.scratch_ptrs.resize(need_ptrs, std::ptr::null());
    }
    if prep.scratch_meta.len() < np.max(1) {
        prep.scratch_meta.resize(np.max(1), 0);
    }
    prep.data.ab_same = prep.ab_same.as_mut_ptr() as *mut f64;
    prep.data.idx_same = prep.idx_same.as_mut_ptr();
    prep.data.ab_mix = prep.ab_mix.as_mut_ptr() as *mut f64;
    prep.data.rate_mix = prep.rate_mix.as_mut_ptr();
    prep.data.idx_mix = prep.idx_mix.as_mut_ptr();
    prep.data.lkb = prep.lkb.as_mut_ptr();

    let args = kernels::LkArgs {
        nc: nc as i32,
        wa: p_a.weights.as_ptr(),
        wb: p_b.weights.as_ptr(),
        ca: p_a.codes.as_ptr(),
        cb: p_b.codes.as_ptr(),
        va: p_a.vectors.as_ptr(),
        vb: p_b.vectors.as_ptr(),
        code_freq: tm.code_freq.as_ptr() as *const f64,
        expeigen: std::ptr::null(),
        ratecat: rates.ratecat.as_ptr(),
        act_a: p_a.active_mask.as_ptr(),
        act_b: p_b.active_mask.as_ptr(),
        vec_a: p_a.vec_mask.as_ptr(),
        vec_b: p_b.vec_mask.as_ptr(),
    };
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let used = unsafe {
        kernels::ft_lk_prep_build(
            &args,
            n_pos,
            nr as i32,
            &mut prep.data,
            prep.scratch_mix.as_mut_ptr(),
            prep.scratch_ptrs.as_mut_ptr(),
            prep.scratch_meta.as_mut_ptr(),
        )
    };
    assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
    debug_assert_eq!(prep.data.n_act as usize, n_act);
    Some(prep)
}
