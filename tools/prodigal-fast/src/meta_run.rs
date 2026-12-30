//! Metagenomic batch execution.
//!
//! Small sequences: one task per sequence, models evaluated in upstream order
//! with a running best (exactly upstream's loop, zero recomputation).
//! Large sequences: models evaluated in parallel, the first-maximum winner is
//! picked in model order and re-evaluated once to rebuild its node state.

use crate::pipeline::*;
use crate::sequence::*;

const BIG_MIN: usize = 100_000;

fn need_mot(plan: &[(usize, bool)], mm: &MetaModels) -> bool {
    plan.iter().any(|&(m, _)| mm.bins[m].tinf.uses_sd == 0)
}


fn group_of(mm: &MetaModels, m: usize) -> usize {
    if mm.bins[m].tinf.trans_table == 11 { 1 } else { 0 }
}

fn build_groups(enc: &EncSeq, rec: &Record, plan: &[(usize, bool)], mm: &MetaModels, opt: &Options) -> [Option<Group>; 2] {
    let mut fresh: [Option<Group>; 2] = [None, None];
    for &(m, _) in plan {
        let g = group_of(mm, m);
        if fresh[g].is_none() {
            fresh[g] = Some(Group::build(enc, rec, mm.bins[m].tinf.trans_table, opt.closed, need_mot(plan, mm), mm));
        }
    }
    fresh
}

/// Evaluate a contiguous slice of GC-sorted models in `mm.dc_t` (up to 16 per
/// SIMD coding-chain pass), reusing `scratch`. Calls `f(orig_model_id, converted, path_score, raw_slice)`.
#[allow(clippy::too_many_arguments)]
fn eval_contig_batch(
    enc: &EncSeq,
    grp: &Group,
    gc_list: &[(f64, usize)],
    col_base: usize,
    r: std::ops::Range<usize>,
    first_orig: usize,
    mm: &MetaModels,
    opt: &Options,
    scratch: &mut EvalScratch,
    mut f: impl FnMut(usize, bool, f64, &[f64]),
) {
    let nm = r.len();
    raw_contig_into(grp, mm, col_base + r.start, nm, &mut scratch.raw);
    let nn = grp.lite.len();
    let raw = std::mem::take(&mut scratch.raw);
    for (b, idx) in r.enumerate() {
        let m = gc_list[idx].1;
        let converted = m != first_orig;
        let raw_slice = &raw[b * nn..(b + 1) * nn];
        let sc = meta_eval_score(enc, grp, converted, m, mm, opt.closed, Some(raw_slice), scratch);
        f(m, converted, sc, raw_slice);
    }
    scratch.raw = raw;
}

/// Upstream's per-sequence loop (running best with exact original model-order
/// tie-breaking), run on one thread using zero-gather contiguous GC-sorted SIMD.
fn meta_seq_sequential(rec: Record, mm: &MetaModels, opt: &Options, sinks: &Sinks, scratch: &mut EvalScratch) -> SeqOut {
    let seq = rec.seq;
    let useq = rec.useq;
    let enc = EncSeq::new(seq, useq);
    let rec_meta = Record { num: rec.num, header: rec.header, seq: Vec::new(), useq: Vec::new(), gc: rec.gc, masks: rec.masks };
    let (r4, f4, r11, f11) = meta_plan_gc(rec_meta.gc, mm);
    let need_m = mm.gc_tt4[r4.clone()].iter().any(|&(_, m)| mm.bins[m].tinf.uses_sd == 0)
        || mm.gc_tt11[r11.clone()].iter().any(|&(_, m)| mm.bins[m].tinf.uses_sd == 0);
    let mut fresh: [Option<Group>; 2] = [None, None];
    if !r4.is_empty() {
        fresh[0] = Some(Group::build(&enc, &rec_meta, 4, opt.closed, need_m, mm));
    }
    if !r11.is_empty() {
        fresh[1] = Some(Group::build(&enc, &rec_meta, 11, opt.closed, need_m, mm));
    }
    let mut max_score = -100.0f64;
    let mut win_m = usize::MAX;
    let mut win_conv = false;
    let mut win_raw = std::mem::take(&mut scratch.win_raw);
    win_raw.clear();

    let mut run_group = |g: usize, gc_list: &[(f64, usize)], col_base: usize, r: std::ops::Range<usize>, first_orig: usize| {
        if r.is_empty() {
            return;
        }
        let grp = fresh[g].as_ref().unwrap();
        scratch.dp.reset_star_ptr(grp.lite.len());
        let mut a = r.start;
        while a < r.end {
            let b = (a + 16).min(r.end);
            eval_contig_batch(&enc, grp, gc_list, col_base, a..b, first_orig, mm, opt, scratch, |m, conv, sc, rs| {
                // Exact upstream tie-break: first maximum in 0..50 model order wins.
                if sc > max_score || (sc == max_score && m < win_m) {
                    max_score = sc;
                    win_m = m;
                    win_conv = conv;
                    win_raw.clear();
                    win_raw.extend_from_slice(rs);
                }
            });
            a = b;
        }
    };
    run_group(0, &mm.gc_tt4, 48, r4, f4);
    run_group(1, &mm.gc_tt11, 0, r11, f11);
    assert!(win_m != usize::MAX, "no metagenomic bin within GC range");
    let grp = fresh[group_of(mm, win_m)].as_ref().unwrap();
    let (_sc, ipath) = meta_eval_into(&enc, grp, win_conv, win_m, mm, opt.closed, Some(&win_raw), scratch);
    let mut win_nodes = std::mem::take(&mut scratch.nodes);
    let out = meta_finish_fast(
        &rec_meta,
        &enc,
        mm,
        win_m,
        win_conv,
        grp,
        &mut win_nodes,
        ipath,
        Some(&win_raw),
        scratch,
        opt,
        sinks,
    );
    scratch.nodes = win_nodes;
    scratch.win_raw = win_raw;
    out
}

/// Large sequences: contiguous GC-sorted chunks evaluated in parallel, the
/// first maximum in original model order wins and is re-evaluated once.
fn meta_seq_parallel(rec: Record, mm: &MetaModels, opt: &Options, sinks: &Sinks) -> SeqOut {
    let seq = rec.seq;
    let useq = rec.useq;
    let enc = EncSeq::new(seq, useq);
    let rec_meta = Record { num: rec.num, header: rec.header, seq: Vec::new(), useq: Vec::new(), gc: rec.gc, masks: rec.masks };
    let (r4, f4, r11, f11) = meta_plan_gc(rec_meta.gc, mm);
    let need_m = mm.gc_tt4[r4.clone()].iter().any(|&(_, m)| mm.bins[m].tinf.uses_sd == 0)
        || mm.gc_tt11[r11.clone()].iter().any(|&(_, m)| mm.bins[m].tinf.uses_sd == 0);
    let mut fresh: [Option<Group>; 2] = [None, None];
    if !r4.is_empty() {
        fresh[0] = Some(Group::build(&enc, &rec_meta, 4, opt.closed, need_m, mm));
    }
    if !r11.is_empty() {
        fresh[1] = Some(Group::build(&enc, &rec_meta, 11, opt.closed, need_m, mm));
    }
    let n_models = r4.len() + r11.len();
    let width = n_models.div_ceil(opt.threads.max(1)).clamp(1, 16);
    // Tasks: (group_idx, col_base, range, first_orig)
    let mut tasks: Vec<(usize, usize, std::ops::Range<usize>, usize)> = Vec::new();
    for (g, col_base, r, f) in [(0, 48, r4, f4), (1, 0, r11, f11)] {
        let mut a = r.start;
        while a < r.end {
            let b = (a + width).min(r.end);
            tasks.push((g, col_base, a..b, f));
            a = b;
        }
    }
    let per = crate::pool::par_map_scratch(tasks.len(), opt.threads, EvalScratch::default, |scratch, k| {
        let (g, col_base, ref r, first_orig) = tasks[k];
        let grp = fresh[g].as_ref().unwrap();
        scratch.dp.reset_star_ptr(grp.lite.len());
        let gc_list = if g == 0 { &mm.gc_tt4 } else { &mm.gc_tt11 };
        let mut v = Vec::new();
        eval_contig_batch(&enc, grp, gc_list, col_base, r.clone(), first_orig, mm, opt, scratch, |m, conv, sc, _| {
            v.push((m, conv, sc));
        });
        v
    });
    let mut max_score = -100.0f64;
    let mut win_m = usize::MAX;
    let mut win_conv = false;
    for v in per {
        for (m, conv, sc) in v {
            if sc > max_score || (sc == max_score && m < win_m) {
                max_score = sc;
                win_m = m;
                win_conv = conv;
            }
        }
    }
    assert!(win_m != usize::MAX, "no metagenomic bin within GC range");
    let grp = fresh[group_of(mm, win_m)].as_ref().unwrap();
    let mut scratch = EvalScratch::default();
    let (_sc, ipath) = meta_eval_into(&enc, grp, win_conv, win_m, mm, opt.closed, None, &mut scratch);
    let mut win_nodes = std::mem::take(&mut scratch.nodes);
    meta_finish_fast(&rec_meta, &enc, mm, win_m, win_conv, grp, &mut win_nodes, ipath, None, &mut scratch, opt, sinks)
}

pub fn run_meta_batch(batch: Vec<Record>, mm: &MetaModels, opt: &Options, sinks: &Sinks) -> Vec<SeqOut> {
    let n = batch.len();
    let mut slots: Vec<std::sync::Mutex<Option<Record>>> = batch.into_iter().map(|r| std::sync::Mutex::new(Some(r))).collect();
    let lens: Vec<usize> = slots.iter().map(|m| m.lock().unwrap().as_ref().unwrap().seq.len()).collect();
    let total: usize = lens.iter().sum();
    let share = total / opt.threads.max(1);
    let big = |k: usize| opt.threads > 1 && lens[k] >= BIG_MIN && lens[k] > share;
    let mut outs: Vec<Option<SeqOut>> = (0..n).map(|_| None).collect();
    let mut bigs: Vec<usize> = (0..n).filter(|&k| big(k)).collect();
    bigs.sort_by_key(|&k| std::cmp::Reverse(lens[k]));
    for &k in &bigs {
        let rec = slots[k].get_mut().unwrap().take().unwrap();
        outs[k] = Some(meta_seq_parallel(rec, mm, opt, sinks));
    }
    let mut order: Vec<usize> = (0..n).filter(|&k| !big(k)).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(lens[k]));
    let res = crate::pool::par_map_scratch(order.len(), opt.threads, EvalScratch::default, |scratch, q| {
        let rec = slots[order[q]].lock().unwrap().take().unwrap();
        meta_seq_sequential(rec, mm, opt, sinks, scratch)
    });
    for (k, so) in order.into_iter().zip(res) {
        outs[k] = Some(so);
    }
    outs.into_iter().map(|o| o.unwrap()).collect()
}

/// CPU evaluation of batch[idx] (borrowed slice, used by GPU fallback).
fn run_meta_cpu(batch: &[Record], idx: &[usize], mm: &MetaModels, opt: &Options, sinks: &Sinks) -> Vec<(usize, SeqOut)> {
    let total: usize = idx.iter().map(|&k| batch[k].seq.len()).sum();
    let share = total / opt.threads.max(1);
    let big = |k: usize| opt.threads > 1 && batch[k].seq.len() >= BIG_MIN && batch[k].seq.len() > share;
    let mut bigs: Vec<usize> = idx.iter().copied().filter(|&k| big(k)).collect();
    bigs.sort_by_key(|&k| std::cmp::Reverse(batch[k].seq.len()));
    let mut outs = Vec::with_capacity(idx.len());
    for &k in &bigs {
        let r = &batch[k];
        let rec = Record { num: r.num, header: r.header.clone(), seq: r.seq.clone(), useq: r.useq.clone(), gc: r.gc, masks: r.masks.clone() };
        outs.push((k, meta_seq_parallel(rec, mm, opt, sinks)));
    }
    let mut order: Vec<usize> = idx.iter().copied().filter(|&k| !big(k)).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(batch[k].seq.len()));
    let res = crate::pool::par_map_scratch(order.len(), opt.threads, EvalScratch::default, |scratch, q| {
        let r = &batch[order[q]];
        let rec = Record { num: r.num, header: r.header.clone(), seq: r.seq.clone(), useq: r.useq.clone(), gc: r.gc, masks: r.masks.clone() };
        meta_seq_sequential(rec, mm, opt, sinks, scratch)
    });
    outs.extend(order.into_iter().zip(res));
    outs
}

/// GPU path, in three phases so the driver can overlap them across batches
/// (prepare k+1 on the CPU while the GPU executes k):
/// * prepare: per sequence nodes, model-independent tables and DP plan, the
///   flat device layout; sequences the GPU does not take are run entirely on
///   the CPU here;
/// * execute: every (sequence, model) pair is scored and run through the DP
///   on the GPU; one path score per pair comes back;
/// * finish: winners (first maximum in model order, as upstream) are
///   re-evaluated on the CPU to rebuild their node state, then formatted.
pub struct GpuBatch {
    pub batch: Vec<Record>,
    preps: Vec<Prep>,
    flat: crate::gpu::Flat,
    /// (flat group, model, converted, sequence, plan index)
    pairs: Vec<(usize, usize, bool, usize, usize)>,
    cpu_outs: Vec<Option<SeqOut>>,
}

struct Prep {
    enc: EncSeq,
    plan: Vec<(usize, bool)>,
    fresh: [Option<Group>; 2],
    ok: bool,
}

pub fn gpu_prepare(batch: Vec<Record>, mm: &MetaModels, opt: &Options, sinks: &Sinks) -> GpuBatch {
    let tprep = crate::pool::prof::a(17);
    let mut res: Vec<(Prep, Option<crate::gpu::Flat>)> = crate::pool::par_map(batch.len(), opt.threads, |k| {
        let rec = &batch[k];
        let enc = EncSeq::new(rec.seq.clone(), rec.useq.clone());
        let plan = meta_plan(rec.gc, mm);
        let fresh = build_groups(&enc, rec, &plan, mm, opt);
        let ok = fresh.iter().flatten().all(crate::gpu::eligible);
        if !ok {
            // too large (or untabulated length factor): CPU path, below
            return (Prep { enc, plan, fresh: [None, None], ok }, None);
        }
        let _t = crate::pool::prof::a(13);
        let mut f = crate::gpu::Flat::new();
        for grp in fresh.iter().flatten() {
            f.push(grp, mm);
        }
        (Prep { enc, plan, fresh, ok }, Some(f))
    });
    drop(tprep);
    let mut cpu_outs: Vec<Option<SeqOut>> = (0..batch.len()).map(|_| None).collect();
    let cpu_idx: Vec<usize> = (0..batch.len()).filter(|&k| !res[k].0.ok).collect();
    for (k, so) in run_meta_cpu(&batch, &cpu_idx, mm, opt, sinks) {
        cpu_outs[k] = Some(so);
    }
    let tf = crate::pool::prof::a(15);
    let mut pairs = Vec::new();
    let mut preps = Vec::with_capacity(res.len());
    let mut parts = Vec::new();
    let mut base = 0usize;
    for (k, (p, f)) in res.drain(..).enumerate() {
        if let Some(f) = f {
            let mut gidx = [usize::MAX; 2];
            let mut n = 0;
            for g in 0..2 {
                if p.fresh[g].is_some() {
                    gidx[g] = base + n;
                    n += 1;
                }
            }
            base += f.ngroups();
            for (q, &(m, conv)) in p.plan.iter().enumerate() {
                pairs.push((gidx[group_of(mm, m)], m, conv, k, q));
            }
            parts.push(f);
        }
        preps.push(p);
    }
    let flat = crate::gpu::Flat::merge(&parts, opt.threads);
    // freeing ~GBs of pages is slow; do it off the critical path
    std::thread::spawn(move || drop(parts));
    // similar sizes in a warp: largest first
    pairs.sort_by_key(|x| std::cmp::Reverse(flat.nn[x.0]));
    drop(tf);
    GpuBatch { batch, preps, flat, pairs, cpu_outs }
}

/// Run the batch's pairs on the GPU; None on any GPU error.
pub fn gpu_execute(gb: &mut GpuBatch, gpu: &crate::gpu::Gpu, mm: &MetaModels, opt: &Options) -> Option<Vec<f64>> {
    if gb.pairs.is_empty() {
        return Some(Vec::new());
    }
    let ok = gpu.load(&gb.flat, opt.closed);
    let bulk = gb.flat.take_bulk();
    std::thread::spawn(move || drop(bulk));
    if !ok {
        return None;
    }
    let check = std::env::var_os("PF_CHECK_GPU").is_some();
    // node-pairs per GPU run (bounds device scratch: ~130 B per node-pair)
    let budget: usize = std::env::var("PF_GPU_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(24 << 20);
    let (flat, pairs, preps, batch) = (&gb.flat, &gb.pairs, &gb.preps, &gb.batch);
    let mut out = Vec::with_capacity(pairs.len());
    let mut a = 0;
    while a < pairs.len() {
        let mut b = a;
        let mut n = 0usize;
        while b < pairs.len() && (b == a || n + flat.nn[pairs[b].0] <= budget) {
            n += flat.nn[pairs[b].0];
            b += 1;
        }
        let pl: Vec<(usize, usize, bool)> = pairs[a..b].iter().map(|x| (x.0, x.1, x.2)).collect();
        let (path, ns) = gpu.run(flat, &pl, check)?;
        if let Some(ns) = ns {
            // verification: node scores and path scores vs the CPU, bitwise
            let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
            let mut off = 0usize;
            for (x, &(_, m, conv, k, _)) in pairs[a..b].iter().enumerate() {
                let p = &preps[k];
                let grp = p.fresh[group_of(mm, m)].as_ref().unwrap();
                let nn = grp.lite.len();
                let mut cpu = crate::mscore::Scores::default();
                grp.score_lite(conv, m, mm, opt.closed, None, &mut cpu);
                for i in 0..nn {
                    assert!(
                        same(cpu.cscore[i], ns.c[off + i])
                            && same(cpu.sscore[i], ns.s[off + i])
                            && same(cpu.rscore[i], ns.r[off + i])
                            && same(cpu.uscore[i], ns.u[off + i]),
                        "GPU/CPU node score mismatch: seq {} model {m} node {i}",
                        batch[k].num
                    );
                }
                let (sc, _, _) = meta_eval(&p.enc, grp, conv, m, mm, opt.closed, None);
                assert!(same(sc, path[x]), "GPU/CPU path score mismatch: seq {} model {m}: cpu {sc} gpu {}", batch[k].num, path[x]);
                off += nn;
            }
        }
        out.extend_from_slice(&path);
        a = b;
    }
    Some(out)
}

pub fn gpu_finish(gb: GpuBatch, path: Option<Vec<f64>>, mm: &MetaModels, opt: &Options, sinks: &Sinks) -> Vec<SeqOut> {
    let GpuBatch { batch, preps, pairs, mut cpu_outs, .. } = gb;
    let gpu_idx: Vec<usize> = (0..batch.len()).filter(|&k| preps[k].ok).collect();
    let Some(path) = path else {
        eprint!("Warning: GPU execution failed; finishing on the CPU.\n");
        drop(preps);
        for (k, so) in run_meta_cpu(&batch, &gpu_idx, mm, opt, sinks) {
            cpu_outs[k] = Some(so);
        }
        return cpu_outs.into_iter().map(|o| o.unwrap()).collect();
    };
    let mut scores: Vec<Vec<f64>> = preps.iter().map(|p| vec![0.0; p.plan.len()]).collect();
    for (x, &(_, _, _, k, q)) in pairs.iter().enumerate() {
        scores[k][q] = path[x];
    }
    let fin = crate::pool::par_map(gpu_idx.len(), opt.threads, |x| {
        let k = gpu_idx[x];
        let p = &preps[k];
        let mut max_score = -100.0f64;
        let mut wq = usize::MAX;
        for (q, &sc) in scores[k].iter().enumerate() {
            if sc > max_score {
                max_score = sc;
                wq = q;
            }
        }
        let (m, converted) = p.plan[wq];
        let grp = p.fresh[group_of(mm, m)].as_ref().unwrap();
        let (_sc, ipath, mut nodes) = meta_eval(&p.enc, grp, converted, m, mm, opt.closed, None);
        meta_finish(&batch[k], &p.enc, mm, m, grp, &mut nodes, ipath, opt, sinks)
    });
    for (x, so) in fin.into_iter().enumerate() {
        cpu_outs[gpu_idx[x]] = Some(so);
    }
    cpu_outs.into_iter().map(|o| o.unwrap()).collect()
}
