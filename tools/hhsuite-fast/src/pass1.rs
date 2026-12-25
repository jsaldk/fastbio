//! First Viterbi pass (no excluded cells) over many templates on the selected engine:
//! the CUDA warp-wavefront kernel or the AVX-512/AVX2 lane kernels on all workers.
//! Both are bit-identical to upstream's `AlignWithOutCellOff` + `Backtrace` per template, so
//! the engine and the batching never change results.

use crate::gpu::{Cuda, ViterbiBatch};
use crate::hmm::Hmm;
use crate::viterbi_simd::{align_batch, best_width, simd_tr, QProfile, TView, VitOut, Workspace};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Template rows in kernel layout (emissions rows 0..=L, transitions in kernel order).
pub struct KTemplate {
    pub l: usize,
    pub p: Vec<f32>,
    pub tr: Vec<f32>,
}

impl KTemplate {
    pub fn from_hmm(h: &Hmm) -> KTemplate {
        let mut p = Vec::with_capacity((h.l + 1) * 20);
        let mut tr = Vec::with_capacity((h.l + 1) * 7);
        for i in 0..=h.l {
            p.extend_from_slice(&h.p[i]);
            tr.extend_from_slice(&simd_tr(&h.tr[i]));
        }
        KTemplate { l: h.l, p, tr }
    }

    pub fn view(&self) -> TView<'_> {
        TView { l: self.l, p: &self.p, tr: &self.tr }
    }
}

pub fn query_profile(q: &Hmm) -> QProfile {
    let mut qp = QProfile { lq: q.l, p: Vec::with_capacity((q.l + 1) * 20), tr: Vec::with_capacity((q.l + 1) * 7) };
    for i in 0..=q.l {
        qp.p.extend_from_slice(&q.p[i]);
        qp.tr.extend_from_slice(&simd_tr(&q.tr[i]));
    }
    qp
}

#[derive(Clone, Copy)]
pub struct DpParams {
    pub local: bool,
    pub shift: f32,
    pub pen_q: f32,
    pub pen_t: f32,
}

/// Run pass 1 for `ts`, results in input order.
pub fn run(q: &QProfile, ts: &[TView], dp: DpParams, gpu: Option<&Cuda>) -> Vec<VitOut> {
    if ts.is_empty() {
        return Vec::new();
    }
    match gpu {
        Some(c) => run_gpu(q, ts, dp, c),
        None => run_cpu(q, ts, dp),
    }
}

fn run_cpu(q: &QProfile, ts: &[TView], dp: DpParams) -> Vec<VitOut> {
    let width = best_width();
    // longest first, so lanes of a batch have similar lengths (padding wastes lanes)
    let mut order: Vec<usize> = (0..ts.len()).collect();
    order.sort_by(|&a, &b| ts[b].l.cmp(&ts[a].l).then(a.cmp(&b)));
    let batches: Vec<&[usize]> = order.chunks(width).collect();
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<VitOut>>> = Mutex::new((0..ts.len()).map(|_| None).collect());
    let nw = crate::util::workers().min(batches.len()).max(1);
    let work = || {
        let mut ws = Workspace::default();
        let mut local: Vec<(usize, VitOut)> = Vec::new();
        loop {
            let b = next.fetch_add(1, Ordering::Relaxed);
            if b >= batches.len() {
                break;
            }
            let views: Vec<TView> = batches[b].iter().map(|&k| TView { l: ts[k].l, p: ts[k].p, tr: ts[k].tr }).collect();
            let res = align_batch(q, &views, dp.local, dp.shift, dp.pen_q, dp.pen_t, width, &mut ws);
            local.extend(batches[b].iter().copied().zip(res));
        }
        let mut o = out.lock().unwrap();
        for (k, v) in local {
            o[k] = Some(v);
        }
    };
    if nw == 1 {
        work();
    } else {
        std::thread::scope(|sc| {
            for _ in 0..nw {
                sc.spawn(work);
            }
        });
    }
    out.into_inner().unwrap().into_iter().map(|v| v.expect("pass1: template not aligned")).collect()
}

/// Run an alternative Viterbi pass (with excluded cells) on CPU using the widest SIMD kernel.
pub fn run_cpu_cell_off(
    q: &QProfile,
    ts: &[TView],
    excluded: &[&[crate::viterbi::ExcludedPath]],
    dp: DpParams,
) -> Vec<VitOut> {
    if ts.is_empty() {
        return Vec::new();
    }
    let width = best_width();
    let mut order: Vec<usize> = (0..ts.len()).collect();
    order.sort_by(|&a, &b| ts[b].l.cmp(&ts[a].l).then(a.cmp(&b)));
    let batches: Vec<&[usize]> = order.chunks(width).collect();
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<VitOut>>> = Mutex::new((0..ts.len()).map(|_| None).collect());
    let nw = crate::util::workers().min(batches.len()).max(1);
    let work = || {
        let mut ws = Workspace::default();
        let mut local: Vec<(usize, VitOut)> = Vec::new();
        loop {
            let b = next.fetch_add(1, Ordering::Relaxed);
            if b >= batches.len() {
                break;
            }
            let views: Vec<TView> = batches[b].iter().map(|&k| TView { l: ts[k].l, p: ts[k].p, tr: ts[k].tr }).collect();
            let exs: Vec<&[crate::viterbi::ExcludedPath]> = batches[b].iter().map(|&k| excluded[k]).collect();
            let res = crate::viterbi_simd::align_batch_cell_off(q, &views, &exs, dp.local, dp.shift, dp.pen_q, dp.pen_t, width, &mut ws);
            local.extend(batches[b].iter().copied().zip(res));
        }
        let mut o = out.lock().unwrap();
        for (k, v) in local {
            o[k] = Some(v);
        }
    };
    if nw == 1 {
        work();
    } else {
        std::thread::scope(|sc| {
            for _ in 0..nw {
                sc.spawn(work);
            }
        });
    }
    out.into_inner().unwrap().into_iter().map(|v| v.expect("alt pass: template not aligned")).collect()
}

fn run_gpu(q: &QProfile, ts: &[TView], dp: DpParams, cuda: &Cuda) -> Vec<VitOut> {
    let prof = std::env::var("HHSF_CUDA_PROFILE").is_ok_and(|v| v == "1");
    let t0 = std::time::Instant::now();
    let n = ts.len();
    let rows: usize = ts.iter().map(|t| t.l + 1).sum();
    let mut t_p = Vec::with_capacity(rows * 20);
    let mut t_tr = Vec::with_capacity(rows * 7);
    let (mut off, mut len, mut poff) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut r, mut ptot) = (0i64, 0i64);
    for t in ts {
        off.push(r);
        len.push(t.l as i32);
        poff.push(ptot);
        t_p.extend_from_slice(&t.p[..(t.l + 1) * 20]);
        t_tr.extend_from_slice(&t.tr[..(t.l + 1) * 7]);
        r += t.l as i64 + 1;
        ptot += (q.lq + t.l + 2) as i64;
    }
    let (mut score, mut i2, mut j2, mut ns, mut mc) = (vec![0f32; n], vec![0i32; n], vec![0i32; n], vec![0i32; n], vec![0i32; n]);
    let (mut pi, mut pj, mut ps) = (vec![0i32; ptot as usize], vec![0i32; ptot as usize], vec![0u8; ptot as usize]);
    let b = ViterbiBatch {
        lq: q.lq as i32,
        ntemplates: n as i32,
        local: dp.local as i32,
        shift: dp.shift,
        penalty_gap_query: dp.pen_q,
        penalty_gap_template: dp.pen_t,
        q_p: q.p.as_ptr(),
        q_tr: q.tr.as_ptr(),
        t_p: t_p.as_ptr(),
        t_tr: t_tr.as_ptr(),
        t_row_off: off.as_ptr(),
        t_len: len.as_ptr(),
        path_off: poff.as_ptr(),
        path_total: ptot,
        t_rows_total: r,
        score: score.as_mut_ptr(),
        i2: i2.as_mut_ptr(),
        j2: j2.as_mut_ptr(),
        nsteps: ns.as_mut_ptr(),
        matched_cols: mc.as_mut_ptr(),
        path_i: pi.as_mut_ptr(),
        path_j: pj.as_mut_ptr(),
        path_state: ps.as_mut_ptr(),
    };
    let t1 = std::time::Instant::now();
    if let Err(e) = cuda.viterbi(&b) {
        panic!("CUDA Viterbi failed on {}: {e}", cuda.device);
    }
    let t2 = std::time::Instant::now();
    let out: Vec<VitOut> = (0..n)
        .map(|k| {
            let o = poff[k] as usize;
            let m = ns[k] as usize;
            VitOut {
                score: score[k],
                i2: i2[k],
                j2: j2[k],
                nsteps: ns[k],
                matched_cols: mc[k],
                i_steps: pi[o..o + m + 1].to_vec(),
                j_steps: pj[o..o + m + 1].to_vec(),
                states: ps[o..o + m + 1].to_vec(),
            }
        })
        .collect();
    if prof {
        eprintln!(
            "[cuda] host: pack {:.2} ms, call {:.2} ms, unpack {:.2} ms",
            (t1 - t0).as_secs_f64() * 1e3,
            (t2 - t1).as_secs_f64() * 1e3,
            t2.elapsed().as_secs_f64() * 1e3
        );
    }
    out
}
