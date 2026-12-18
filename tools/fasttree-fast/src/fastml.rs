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

/// Positions per protein posterior kernel call (stack buffers).
const BLOCK: usize = 64;
/// Below this many positions everything runs on the calling thread.
const MIN_PAR_POS: usize = 192;
/// Minimum positions per parallel task.
const MIN_TASK_POS: usize = 64;

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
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
fn drive(p1: &Profile, p2: &Profile, np: usize, out_vec: &(dyn Fn(f64, u8, f64, u8) -> bool + Sync),
         job: &(dyn Fn(usize, usize, [usize; 3]) -> usize + Sync)) -> usize {
    let nt = pool::n_threads();
    if np < MIN_PAR_POS || nt <= 1 {
        return job(0, np, [0, 0, 0]);
    }
    let n_tasks = nt.min(np / MIN_TASK_POS).max(1);
    let len = (np + n_tasks - 1) / n_tasks;
    let mut offs: Vec<[usize; 3]> = Vec::with_capacity(n_tasks + 1);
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
    offs[n_tasks][2]
}

#[inline(always)]
fn not_gapgap(w1: f64, c1: u8, w2: f64, c2: u8) -> bool {
    !((c1 == NOCODE) & (c2 == NOCODE) & (w1 == 0.0) & (w2 == 0.0))
}

/// Output vector buffer of exactly the size the output profile needs (positions where
/// `out_vec` holds): one allocation per profile and no shrinking, which kept freed tails
/// as heap holes (up to ~2x upstream peak RSS).
fn out_buffer(p1: &Profile, p2: &Profile, np: usize, nc: usize, out_vec: &dyn Fn(f64, u8, f64, u8) -> bool) -> Vec<f64> {
    let (w1, c1, w2, c2) = (&p1.weights[..np], &p1.codes[..np], &p2.weights[..np], &p2.codes[..np]);
    let mut n = 0usize;
    for i in 0..np {
        n += out_vec(w1[i], c1[i], w2[i], c2[i]) as usize;
    }
    let mut v: Vec<f64> = Vec::with_capacity(n * nc);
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
    let _ = (len1, len2);
    let np = n_pos as usize;
    let mats = aa_mats(tm);
    let mut out_codes: Vec<u8> = vec![NOCODE; np];
    let mut out_weights: Vec<f64> = vec![1.0; np];
    let mut out_vectors: Vec<f64> = out_buffer(p1, p2, np, 20, &not_gapgap);
    let pw = SyncPtr(out_weights.as_mut_ptr());
    let pv = SyncPtr(out_vectors.as_mut_ptr());
    let f_gap: &[f64; MAXCODES] = &tm.code_freq[NOCODE as usize];
    let fail = std::sync::atomic::AtomicUsize::new(usize::MAX);

    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        let [mut iv1, mut iv2, mut ivout] = iv;
        let ivout_start = ivout;
        let mut fm1 = [0.0f64; BLOCK * 20];
        let mut fm2 = [0.0f64; BLOCK * 20];
        let mut f1mix = [0.0f64; 20];
        let mut f2mix = [0.0f64; 20];
        let mut n = 0usize;
        let mut first_pos = [0usize; BLOCK];
        let flush = |n: &mut usize, first_pos: &[usize; BLOCK], fm1: &[f64], fm2: &[f64], ivout: &mut usize| {
            if *n > 0 {
                let fout = unsafe { std::slice::from_raw_parts_mut(pv.at(*ivout * 20), *n * 20) };
                if let Err(k) = kernels::post_aa_batch(&mats, *n, fm1, fm2, F_POST_TOTAL_TOLERANCE, fout) {
                    fail.fetch_min(first_pos[k], std::sync::atomic::Ordering::Relaxed);
                }
                *ivout += *n;
                *n = 0;
            }
        };
        for i in start..end {
            let (w1, c1, w2, c2) = (p1.weights[i], p1.codes[i], p2.weights[i], p2.codes[i]);
            if c1 == NOCODE && c2 == NOCODE && w1 == 0.0 && w2 == 0.0 {
                unsafe { *pw.at(i) = 0.0 };
                continue;
            }
            let i_rate = rates.ratecat[i] as usize;
            let e1 = &expeigen1[i_rate * 20..i_rate * 20 + 20];
            let e2 = &expeigen2[i_rate * 20..i_rate * 20 + 20];
            let f1: &[f64] = if has_vec(w1, c1) {
                let s = &p1.vectors[iv1 * 20..iv1 * 20 + 20];
                iv1 += 1;
                s
            } else {
                let base = &tm.code_freq[c1 as usize];
                if w1 > 0.0 && w1 < 1.0 {
                    for j in 0..20 {
                        f1mix[j] = w1 * base[j] + (1.0 - w1) * f_gap[j];
                    }
                    &f1mix
                } else {
                    base
                }
            };
            let f2: &[f64] = if has_vec(w2, c2) {
                let s = &p2.vectors[iv2 * 20..iv2 * 20 + 20];
                iv2 += 1;
                s
            } else {
                let base = &tm.code_freq[c2 as usize];
                if w2 > 0.0 && w2 < 1.0 {
                    for j in 0..20 {
                        f2mix[j] = w2 * base[j] + (1.0 - w2) * f_gap[j];
                    }
                    &f2mix
                } else {
                    base
                }
            };
            let r1 = &mut fm1[n * 20..n * 20 + 20];
            for j in 0..20 {
                r1[j] = f1[j] * e1[j];
            }
            let r2 = &mut fm2[n * 20..n * 20 + 20];
            for j in 0..20 {
                r2[j] = f2[j] * e2[j];
            }
            first_pos[n] = i;
            n += 1;
            if n == BLOCK {
                flush(&mut n, &first_pos, &fm1, &fm2, &mut ivout);
            }
        }
        flush(&mut n, &first_pos, &fm1, &fm2, &mut ivout);
        ivout - ivout_start
    };
    let n_vec_out = drive(p1, p2, np, &not_gapgap, &job);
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
    let _ = &mut out_codes;
    Arc::new(Profile {
        weights: out_weights,
        codes: out_codes,
        vectors: out_vectors,
        n_vectors: n_vec_out as i32,
        code_dist: Vec::new(),
        n_on,
        n_off,
    })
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
    let mut buf = LK_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    buf.clear();
    buf.reserve(np);
    unsafe { buf.set_len(np) }; /* every slot is written by the kernel */
    let site_ptr = site_likelihoods.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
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
    };
    assert!(rates.ratecat.len() >= np && p_a.weights.len() >= np && p_b.weights.len() >= np);
    let pl = SyncPtr(buf.as_mut_ptr());
    let ps = SyncPtr(site_ptr);
    let args_ref = SyncPtr(&args as *const kernels::LkArgs as *mut kernels::LkArgs);
    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        let mut g = unsafe { std::ptr::read(args_ref.at(0)) };
        g.va = unsafe { g.va.add(iv[0] * nc) };
        g.vb = unsafe { g.vb.add(iv[1] * nc) };
        let used = unsafe { kernels::ft_lk_mat_range(&g, start as i32, end as i32, pl.at(0), ps.at(0)) };
        if start == 0 && end == np {
            assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
        }
        0
    };
    drive(p_a, p_b, np, &|_, _, _, _| false, &job);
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
    let mut buf = LK_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    buf.clear();
    buf.reserve(np);
    unsafe { buf.set_len(np) }; /* every slot is written below */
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
    let pl = SyncPtr(buf.as_mut_ptr());
    let ps = SyncPtr(site_ptr);
    let args_ref = SyncPtr(&args as *const kernels::JcArgs as *mut kernels::JcArgs);
    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        let mut g = unsafe { std::ptr::read(args_ref.at(0)) };
        g.va = unsafe { g.va.add(iv[0] * 4) };
        g.vb = unsafe { g.vb.add(iv[1] * 4) };
        let used = unsafe { kernels::ft_lk_jc_range(&g, start as i32, end as i32, pl.at(0), ps.at(0)) };
        if start == 0 && end == np {
            assert!((used & 0xffff_ffff) as i32 == p_a.n_vectors && (used >> 32) as i32 == p_b.n_vectors);
        }
        0
    };
    drive(p_a, p_b, np, &|_, _, _, _| false, &job);
    let r = fold_lk(&buf, true);
    LK_BUF.with(|b| *b.borrow_mut() = buf);
    counters::inc(&counters::N_LK_COMPUTE);
    r
}

/* ------------------------------------------------------------------------- */
/* PosteriorProfile with a 4-state transition matrix (GTR)                    */
/* ------------------------------------------------------------------------- */
pub fn posterior_profile_nt_mat(p1: &Profile, p2: &Profile, tm: &TransMat, rates: &Rates, n_pos: i32,
                                n_constraints: i32, expeigen1: &[f64], expeigen2: &[f64]) -> ProfileRef {
    let np = n_pos as usize;
    let out_codes: Vec<u8> = vec![NOCODE; np];
    let mut out_weights: Vec<f64> = vec![1.0; np];
    let mut out_vectors: Vec<f64> = out_buffer(p1, p2, np, 4, &not_gapgap);
    let pw = SyncPtr(out_weights.as_mut_ptr());
    let pv = SyncPtr(out_vectors.as_mut_ptr());
    let f_gap: &[f64; MAXCODES] = &tm.code_freq[NOCODE as usize];
    let job = |start: usize, end: usize, iv: [usize; 3]| -> usize {
        let [mut iv1, mut iv2, mut ivo] = iv;
        let ivo_start = ivo;
        let mut f1mix = [0.0f64; 4];
        let mut f2mix = [0.0f64; 4];
        for i in start..end {
            let (w1, c1, w2, c2) = (p1.weights[i], p1.codes[i], p2.weights[i], p2.codes[i]);
            if c1 == NOCODE && c2 == NOCODE && w1 == 0.0 && w2 == 0.0 {
                unsafe { *pw.at(i) = 0.0 };
                continue;
            }
            let i_rate = rates.ratecat[i] as usize;
            let e1 = &expeigen1[i_rate * 4..i_rate * 4 + 4];
            let e2 = &expeigen2[i_rate * 4..i_rate * 4 + 4];
            let f1: &[f64] = if has_vec(w1, c1) {
                let s = &p1.vectors[iv1 * 4..iv1 * 4 + 4];
                iv1 += 1;
                s
            } else {
                let base = &tm.code_freq[c1 as usize][..4];
                if w1 > 0.0 && w1 < 1.0 {
                    for j in 0..4 {
                        f1mix[j] = w1 * base[j] + (1.0 - w1) * f_gap[j];
                    }
                    &f1mix
                } else {
                    base
                }
            };
            let f2: &[f64] = if has_vec(w2, c2) {
                let s = &p2.vectors[iv2 * 4..iv2 * 4 + 4];
                iv2 += 1;
                s
            } else {
                let base = &tm.code_freq[c2 as usize][..4];
                if w2 > 0.0 && w2 < 1.0 {
                    for j in 0..4 {
                        f2mix[j] = w2 * base[j] + (1.0 - w2) * f_gap[j];
                    }
                    &f2mix
                } else {
                    base
                }
            };
            let mut f_mult1 = [0.0f64; 4];
            let mut f_mult2 = [0.0f64; 4];
            for j in 0..4 {
                f_mult1[j] = f1[j] * e1[j];
                f_mult2[j] = f2[j] * e2[j];
            }
            let mut f_post = [0.0f64; 4];
            for j in 0..4 {
                let mut out1 = 0.0f64;
                let mut out2 = 0.0f64;
                for k in 0..4 {
                    out1 += f_mult1[k] * tm.code_freq[j][k];
                    out2 += f_mult2[k] * tm.code_freq[j][k];
                }
                f_post[j] = out1 * out2 * tm.statinv[j];
            }
            let mut f_post_tot = 0.0f64;
            for j in 0..4 {
                f_post_tot += f_post[j];
            }
            assert!(f_post_tot > F_POST_TOTAL_TOLERANCE, "fPostTot > fPostTotalTolerance");
            let f_post_inv = 1.0 / f_post_tot;
            for j in 0..4 {
                f_post[j] *= f_post_inv;
            }
            let fout = unsafe { std::slice::from_raw_parts_mut(pv.at(ivo * 4), 4) };
            ivo += 1;
            crate::vecops::matrixt_by_vector4(&tm.eigeninv_t[..4], &f_post, fout);
        }
        ivo - ivo_start
    };
    let n_vec_out = drive(p1, p2, np, &not_gapgap, &job);
    let out_vectors = exact(out_vectors, n_vec_out * 4);
    finish_profile(p1, p2, np, n_constraints, out_codes, out_weights, out_vectors, n_vec_out)
}

fn finish_profile(p1: &Profile, p2: &Profile, np: usize, n_constraints: i32, codes: Vec<u8>, weights: Vec<f64>,
                  vectors: Vec<f64>, n_vec: usize) -> ProfileRef {
    let mut n_on = Vec::new();
    let mut n_off = Vec::new();
    if n_constraints > 0 {
        n_on = (0..n_constraints as usize).map(|i| p1.n_on[i] + p2.n_on[i]).collect();
        n_off = (0..n_constraints as usize).map(|i| p1.n_off[i] + p2.n_off[i]).collect();
    }
    counters::add(&counters::N_PROFILE_FREQ_ALLOC, n_vec as i64);
    counters::add(&counters::N_PROFILE_FREQ_AVOID, (np - n_vec) as i64);
    counters::inc(&counters::N_POSTERIOR_COMPUTE);
    Arc::new(Profile { weights, codes, vectors, n_vectors: n_vec as i32, code_dist: Vec::new(), n_on, n_off })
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
    let mut out_vectors: Vec<f64> = out_buffer(p1, p2, np, 4, &out_vec);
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
                    unsafe {
                        *pc.at(i) = NOCODE;
                        *pw.at(i) = 0.0;
                    }
                    continue;
                } else if code1 == NOCODE {
                    unsafe {
                        *pc.at(i) = code2;
                        *pw.at(i) = w2 * (p_same2[i_rate] - p_diff2[i_rate]);
                    }
                    continue;
                } else if code2 == NOCODE {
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
            unsafe {
                *pc.at(i) = NOCODE;
                *pw.at(i) = 1.0;
            }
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
    let n_vec_out = drive(p1, p2, np, &out_vec, &job);
    let out_vectors = exact(out_vectors, n_vec_out * 4);
    finish_profile(p1, p2, np, n_constraints, out_codes, out_weights, out_vectors, n_vec_out)
}
