//! Parallel comparison engine: runs the full p7_Pipeline for every (model, sequence) pair of
//! a model group x sequence batch, on CPU threads with an optional GPU SSV stage.
//!
//! Threads pull work items (model, sequence range) from an atomic counter and block only on
//! thread join; there are no spin barriers, so oversubscribed runs (`taskset -c 0 ... --cpu 8`)
//! finish promptly.

use crate::bg::Bg;
use crate::cuda::Gpu;
use crate::filter::{run_msv_bias_with_nullsc, run_vit_cands, FilterWorkspace, Survivor, VitCand};
use crate::model::ModelCtx;
use crate::msv::Xe;
use crate::pipeline::{Mode, PliConfig};
use crate::domaindef::Ensemble;
use crate::fwdback::{backward_parser_pair, forward_parser_pair};
use crate::gpupipe::CascadeOut;
use crate::post::{f3_pass, post_tail, post_viterbi, Decoded, PostOutcome, PostWorkspace};
use crate::seqio::SeqBatch;
use crate::simd::Isa;
use crate::types::{Hit, PipelineStats};
use crate::vit::Target;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Bounds the full DP matrices (region Forward, envelope rescoring) that post threads hold at
/// once: matrices whose size exceeds DP_GATE_MIN wait while other such matrices hold more than
/// dp_gate_cap() in total (one is always admitted). Called inside DomainDef with the actual
/// region/envelope length (not full target length).
static DP_USED: Mutex<usize> = Mutex::new(0);
static DP_CV: Condvar = Condvar::new();
const DP_GATE_MIN: usize = 4 << 20;

/// DP_GATE_CAP: 192 MB; JACKHMMER_FAST_DP_MB overrides.
fn dp_gate_cap() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("JACKHMMER_FAST_DP_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(192) << 20)
}

pub(crate) struct DpPass(usize);

pub(crate) fn dp_admit(l: usize, q: usize) -> Option<DpPass> {
    let bytes = 2 * (l + 1) * 3 * q * 16;
    if bytes < DP_GATE_MIN {
        return None;
    }
    let mut u = DP_USED.lock().unwrap();
    while *u > 0 && *u + bytes > dp_gate_cap() {
        u = DP_CV.wait(u).unwrap();
    }
    *u += bytes;
    Some(DpPass(bytes))
}

impl Drop for DpPass {
    fn drop(&mut self) {
        *DP_USED.lock().unwrap() -= self.0;
        DP_CV.notify_all();
    }
}

use crate::cuda::GPU_MAX_P;

pub struct Engine {
    pub isa: Isa,
    pub threads: usize,
    pub gpu: Option<Gpu>,
}

/// Results of one model-group x sequence-batch run.
pub struct PairResults {
    /// (model index in group, sequence index in batch, hit); unordered
    pub hits: Vec<(usize, usize, Hit)>,
    /// per-model n_past_{msv,bias,vit,fwd} over this batch's sequences
    pub per_model: Vec<PipelineStats>,
    /// per-sequence [n_past_msv, n_past_bias, n_past_vit, n_past_fwd] over this group's models
    pub per_seq: Vec<[u32; 4]>,
}

struct ThreadOut {
    hits: Vec<(usize, usize, Hit)>,
    per_model: Vec<PipelineStats>,
    per_seq: Vec<[u32; 4]>,
}

impl Engine {
    /// `cfgs[g]` is the pipeline configuration for model g (per-model bit cutoffs loaded).
    /// Hit `seqidx` is `seq_index_base + s`.
    pub fn run(&self, models: &[ModelCtx], cfgs: &[PliConfig], batch: &SeqBatch, seq_index_base: usize) -> PairResults {
        let xe = self.gpu_xe(models, batch);
        self.run_with(models, cfgs, batch, seq_index_base, xe.as_deref())
    }

    /// GPU SSV stage for a model block x batch (None without a GPU). Safe to run on a helper
    /// thread while CPU threads work on another batch.
    pub fn gpu_xe(&self, models: &[ModelCtx], batch: &SeqBatch) -> Option<Vec<Option<Xe>>> {
        self.gpu.as_ref().map(|gpu| {
            let t = crate::prof::start();
            let r = gpu_ssv(gpu, models, batch);
            crate::prof::add(crate::prof::GPU, t, 1);
            r
        })
    }

    /// CPU pipeline for every pair, using precomputed GPU SSV results when given.
    pub fn run_with(
        &self,
        models: &[ModelCtx],
        cfgs: &[PliConfig],
        batch: &SeqBatch,
        seq_index_base: usize,
        gpu_xe: Option<&[Option<Xe>]>,
    ) -> PairResults {
        assert_eq!(models.len(), cfgs.len());
        let g_n = models.len();
        let s_n = batch.n();
        let targets: Vec<Target> = (0..s_n).map(|i| Target { dsq: batch.dsq(i), l: batch.len[i] }).collect();
        let pre_nullsc: Vec<f32> = {
            let mut bg = Bg::new();
            batch
                .len
                .iter()
                .map(|&l| {
                    if l == 0 {
                        0.0
                    } else {
                        bg.set_length(l);
                        bg.null_one(l)
                    }
                })
                .collect()
        };

        // Work items: (model, sequence range) for Phase 1 (SSV/MSV + bias).
        let total_res: usize = batch.len.iter().sum();
        let want_ranges = (self.threads * 16).div_ceil(g_n.max(1)).max(1);
        let per_range = (total_res / want_ranges).max(1);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let (mut st, mut acc) = (0usize, 0usize);
        for s in 0..s_n {
            acc += batch.len[s];
            if acc >= per_range {
                ranges.push((st, s + 1));
                st = s + 1;
                acc = 0;
            }
        }
        if st < s_n {
            ranges.push((st, s_n));
        }

        let _tw = crate::prof::start();
        let need_per_seq = cfgs.iter().any(|c| c.mode == Mode::Scan);
        let mut res = PairResults {
            hits: Vec::new(),
            per_model: vec![PipelineStats::default(); g_n],
            per_seq: if need_per_seq { vec![[0u32; 4]; s_n] } else { Vec::new() },
        };
        let mut all_vit: Vec<Vec<VitCand>> = (0..g_n).map(|_| Vec::new()).collect();
        let mut all_surv: Vec<Vec<Survivor>> = (0..g_n).map(|_| Vec::new()).collect();

        // Phase 1: SSV + MSV + bias in parallel; emit Viterbi candidates and skip-Viterbi survivors.
        let n_items = g_n * ranges.len();
        let next = AtomicUsize::new(0);
        let nthreads = self.threads.min(n_items).max(1);
        let p1_outs: Mutex<Vec<(Vec<PipelineStats>, Vec<[u32; 4]>, Vec<Vec<VitCand>>, Vec<Vec<Survivor>>)>> =
            Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for _ in 0..nthreads {
                sc.spawn(|| {
                    crate::simd::hmmer_fp_init();
                    let mut per_model = vec![PipelineStats::default(); g_n];
                    let mut per_seq = if need_per_seq { vec![[0u32; 4]; s_n] } else { Vec::new() };
                    let mut vit_by_g: Vec<Vec<VitCand>> = (0..g_n).map(|_| Vec::new()).collect();
                    let mut surv_by_g: Vec<Vec<Survivor>> = (0..g_n).map(|_| Vec::new()).collect();
                    let mut fws = FilterWorkspace::default();
                    let mut vit_local: Vec<VitCand> = Vec::new();
                    let mut surv_local: Vec<Survivor> = Vec::new();
                    let mut xe_buf: Vec<Xe> = Vec::new();
                    let mut cur_g = usize::MAX;
                    let mut bg = Bg::new();
                    loop {
                        let it = next.fetch_add(1, Ordering::Relaxed);
                        if it >= n_items {
                            break;
                        }
                        let (g, r) = (it / ranges.len(), it % ranges.len());
                        let (a, b) = ranges[r];
                        let ctx = &models[g];
                        let cfg = &cfgs[g];
                        if g != cur_g {
                            bg = Bg::new();
                            bg.set_filter(ctx.m, &ctx.gm.compo);
                            cur_g = g;
                        }
                        let xe = match gpu_xe {
                            Some(v) if v[g * s_n + a].is_some() => {
                                xe_buf.clear();
                                xe_buf.extend(v[g * s_n + a..g * s_n + b].iter().map(|x| x.unwrap()));
                                Some(&xe_buf[..])
                            }
                            _ => None,
                        };
                        vit_local.clear();
                        surv_local.clear();
                        let mut fst = PipelineStats::default();
                        run_msv_bias_with_nullsc(
                            ctx,
                            &mut bg,
                            cfg,
                            self.isa,
                            &targets[a..b],
                            Some(&pre_nullsc[a..b]),
                            xe,
                            &mut fst,
                            &mut fws,
                            &mut vit_local,
                            &mut surv_local,
                        );
                        if need_per_seq {
                            for (t, &lv) in fws.level.iter().enumerate() {
                                let ps = &mut per_seq[a + t];
                                ps[0] += (lv >= 1) as u32;
                                ps[1] += (lv >= 2) as u32;
                                ps[2] += (lv >= 3) as u32;
                            }
                        }
                        let pm = &mut per_model[g];
                        pm.n_past_msv += fst.n_past_msv;
                        pm.n_past_bias += fst.n_past_bias;
                        pm.n_past_vit += fst.n_past_vit;
                        let vg = &mut vit_by_g[g];
                        for mut c in vit_local.drain(..) {
                            c.t += a;
                            vg.push(c);
                        }
                        let sg = &mut surv_by_g[g];
                        for mut sv in surv_local.drain(..) {
                            sv.t += a;
                            sg.push(sv);
                        }
                    }
                    p1_outs.lock().unwrap().push((per_model, per_seq, vit_by_g, surv_by_g));
                });
            }
        });
        for (pm_v, ps_v, vg_v, sg_v) in p1_outs.into_inner().unwrap() {
            for (d, s) in res.per_model.iter_mut().zip(&pm_v) {
                d.merge(s);
            }
            for (d, s) in res.per_seq.iter_mut().zip(&ps_v) {
                for k in 0..4 {
                    d[k] += s[k];
                }
            }
            for (g, v) in vg_v.into_iter().enumerate() {
                all_vit[g].extend(v);
            }
            for (g, v) in sg_v.into_iter().enumerate() {
                all_surv[g].extend(v);
            }
        }

        // Phase 2: Length-sorted, full-wave SIMD Viterbi across the whole batch per model.
        let vit_w = match self.isa {
            Isa::Avx512 => 32,
            Isa::Avx2 => 16,
            Isa::Portable => 8,
        };
        let vit_chunk = 8 * vit_w;
        let mut vit_tasks: Vec<(usize, usize, usize)> = Vec::new();
        for (g, vc) in all_vit.iter_mut().enumerate() {
            if vc.is_empty() {
                continue;
            }
            vc.sort_unstable_by(|a, b| batch.len[b.t].cmp(&batch.len[a.t]));
            let mut off = 0usize;
            while off < vc.len() {
                let end = (off + vit_chunk).min(vc.len());
                vit_tasks.push((g, off, end));
                off = end;
            }
        }
        if !vit_tasks.is_empty() {
            let n_vt = vit_tasks.len();
            let next = AtomicUsize::new(0);
            let nthreads = self.threads.min(n_vt).max(1);
            let p2_outs: Mutex<Vec<(Vec<PipelineStats>, Vec<[u32; 4]>, Vec<Vec<Survivor>>)>> =
                Mutex::new(Vec::new());
            std::thread::scope(|sc| {
                let all_vit = &all_vit;
                let vit_tasks = &vit_tasks;
                for _ in 0..nthreads {
                    sc.spawn(|| {
                        crate::simd::hmmer_fp_init();
                        let mut per_model = vec![PipelineStats::default(); g_n];
                        let mut per_seq = if need_per_seq { vec![[0u32; 4]; s_n] } else { Vec::new() };
                        let mut surv_by_g: Vec<Vec<Survivor>> = (0..g_n).map(|_| Vec::new()).collect();
                        let mut fws = FilterWorkspace::default();
                        let mut cur_g = usize::MAX;
                        let mut bg = Bg::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= n_vt {
                                break;
                            }
                            let (g, off, end) = vit_tasks[idx];
                            let ctx = &models[g];
                            let cfg = &cfgs[g];
                            if g != cur_g {
                                bg = Bg::new();
                                bg.set_filter(ctx.m, &ctx.gm.compo);
                                cur_g = g;
                            }
                            let mut fst = PipelineStats::default();
                            let before = surv_by_g[g].len();
                            run_vit_cands(
                                ctx,
                                &mut bg,
                                cfg,
                                self.isa,
                                &targets,
                                &all_vit[g][off..end],
                                &mut fst,
                                &mut fws,
                                &mut surv_by_g[g],
                            );
                            per_model[g].n_past_vit += fst.n_past_vit;
                            if need_per_seq {
                                for sv in &surv_by_g[g][before..] {
                                    per_seq[sv.t][2] += 1;
                                }
                            }
                        }
                        p2_outs.lock().unwrap().push((per_model, per_seq, surv_by_g));
                    });
                }
            });
            for (pm_v, ps_v, sg_v) in p2_outs.into_inner().unwrap() {
                for (d, s) in res.per_model.iter_mut().zip(&pm_v) {
                    d.merge(s);
                }
                for (d, s) in res.per_seq.iter_mut().zip(&ps_v) {
                    for k in 0..4 {
                        d[k] += s[k];
                    }
                }
                for (g, v) in sg_v.into_iter().enumerate() {
                    all_surv[g].extend(v);
                }
            }
        }

        // Phase 3: Length-matched 2-way Forward/Backward + DomainDef + Post, LPT-scheduled across models.
        let use_avx2 = self.isa >= Isa::Avx2;
        let mut post_tasks: Vec<(usize, Survivor, Option<Survivor>)> = Vec::new();
        for (g, svs) in all_surv.iter_mut().enumerate() {
            if svs.is_empty() {
                continue;
            }
            if use_avx2 && svs.len() >= 2 {
                svs.sort_unstable_by(|a, b| batch.len[b.t].cmp(&batch.len[a.t]));
                let mut k = 0usize;
                while k + 1 < svs.len() {
                    post_tasks.push((g, svs[k], Some(svs[k + 1])));
                    k += 2;
                }
                if k < svs.len() {
                    post_tasks.push((g, svs[k], None));
                }
            } else {
                for &sv in svs.iter() {
                    post_tasks.push((g, sv, None));
                }
            }
        }
        post_tasks.sort_unstable_by(|a, b| {
            let wa = batch.len[a.1.t] * models[a.0].fb.q;
            let wb = batch.len[b.1.t] * models[b.0].fb.q;
            wb.cmp(&wa)
        });

        let outs: Mutex<Vec<ThreadOut>> = Mutex::new(Vec::new());
        if !post_tasks.is_empty() {
            let n_pt = post_tasks.len();
            let next = AtomicUsize::new(0);
            let nthreads = self.threads.min(n_pt).max(1);
            std::thread::scope(|sc| {
                let post_tasks = &post_tasks;
                for _ in 0..nthreads {
                    sc.spawn(|| {
                        crate::simd::hmmer_fp_init();
                        let mut to = ThreadOut {
                            hits: Vec::new(),
                            per_model: vec![PipelineStats::default(); g_n],
                            per_seq: if need_per_seq { vec![[0u32; 4]; s_n] } else { Vec::new() },
                        };
                        let mut pws = PostWorkspace::new(cfgs[0].seed);
                        let mut cur_g = usize::MAX;
                        let mut bg = Bg::new();
                        let mut fb = None;
                        let run_post_after_fwd = |g: usize,
                                                  sv: &Survivor,
                                                  src: Decoded<'_>,
                                                  pws: &mut PostWorkspace,
                                                  fb: &mut crate::fwdback::FbProfile,
                                                  bg: &mut Bg,
                                                  to: &mut ThreadOut| {
                            let ctx = &models[g];
                            let cfg = &cfgs[g];
                            let s = sv.t;
                            let l = batch.len[s];
                            bg.set_length(l);
                            fb.reconfig_length(l);
                            let desc = batch.desc_str(s);
                            let mut zcfg;
                            let pcfg = if cfg.z_set_by_option {
                                cfg
                            } else {
                                zcfg = cfg.clone();
                                zcfg.z = match cfg.mode {
                                    Mode::Search => (seq_index_base + s + 1) as f64,
                                    Mode::Scan => (ctx.idx + 1) as f64,
                                };
                                &zcfg
                            };
                            let r = post_tail(
                                pws,
                                fb,
                                &ctx.gm,
                                bg,
                                pcfg,
                                batch.name_str(s),
                                None,
                                if desc.is_empty() { None } else { Some(desc) },
                                batch.dsq(s),
                                l,
                                sv.nullsc,
                                sv.filtersc,
                                (seq_index_base + s) as i64,
                                src,
                            );
                            if need_per_seq {
                                to.per_seq[s][3] += 1;
                            }
                            to.per_model[g].n_past_fwd += 1;
                            if let PostOutcome::Hit(h) = r.outcome {
                                to.hits.push((g, s, *h));
                            }
                        };
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= n_pt {
                                break;
                            }
                            let (g, sv0, sv1_opt) = post_tasks[idx];
                            let ctx = &models[g];
                            let cfg = &cfgs[g];
                            if g != cur_g {
                                bg = Bg::new();
                                bg.set_filter(ctx.m, &ctx.gm.compo);
                                fb = Some(ctx.fb.clone());
                                cur_g = g;
                            }
                            let fb = fb.as_mut().unwrap();
                            if let Some(sv1) = sv1_opt {
                                let (s0, s1) = (sv0.t, sv1.t);
                                let (l0, l1) = (batch.len[s0], batch.len[s1]);
                                let tf = crate::prof::start();
                                let (sc0, sc1) = forward_parser_pair(
                                    batch.dsq(s0),
                                    l0,
                                    batch.dsq(s1),
                                    l1,
                                    fb,
                                    &mut pws.oxf,
                                    &mut pws.oxf2,
                                    &mut pws.dpf2,
                                );
                                crate::prof::add(crate::prof::FWD, tf, 2);
                                let p0 = f3_pass(&ctx.gm, cfg, sc0, sv0.filtersc);
                                let p1 = f3_pass(&ctx.gm, cfg, sc1, sv1.filtersc);
                                if p0 && p1 {
                                    let tb = crate::prof::start();
                                    backward_parser_pair(
                                        batch.dsq(s0),
                                        l0,
                                        batch.dsq(s1),
                                        l1,
                                        fb,
                                        &pws.oxf,
                                        &pws.oxf2,
                                        &mut pws.oxb,
                                        &mut pws.oxb2,
                                        &mut pws.dpf2,
                                    );
                                    crate::prof::add(crate::prof::BCK, tb, 2);
                                    run_post_after_fwd(g, &sv0, Decoded::CpuPreFwdBck { fwdsc: sc0 }, &mut pws, fb, &mut bg, &mut to);
                                    std::mem::swap(&mut pws.oxf, &mut pws.oxf2);
                                    std::mem::swap(&mut pws.oxb, &mut pws.oxb2);
                                    run_post_after_fwd(g, &sv1, Decoded::CpuPreFwdBck { fwdsc: sc1 }, &mut pws, fb, &mut bg, &mut to);
                                } else {
                                    if p0 {
                                        run_post_after_fwd(g, &sv0, Decoded::CpuPreFwd { fwdsc: sc0 }, &mut pws, fb, &mut bg, &mut to);
                                    }
                                    if p1 {
                                        std::mem::swap(&mut pws.oxf, &mut pws.oxf2);
                                        run_post_after_fwd(g, &sv1, Decoded::CpuPreFwd { fwdsc: sc1 }, &mut pws, fb, &mut bg, &mut to);
                                    }
                                }
                            } else {
                                let s = sv0.t;
                                let l = batch.len[s];
                                bg.set_length(l);
                                fb.reconfig_length(l);
                                let desc = batch.desc_str(s);
                                let mut zcfg;
                                let pcfg = if cfg.z_set_by_option {
                                    cfg
                                } else {
                                    zcfg = cfg.clone();
                                    zcfg.z = match cfg.mode {
                                        Mode::Search => (seq_index_base + s + 1) as f64,
                                        Mode::Scan => (ctx.idx + 1) as f64,
                                    };
                                    &zcfg
                                };
                                let r = post_viterbi(
                                    &mut pws,
                                    fb,
                                    &ctx.gm,
                                    &bg,
                                    pcfg,
                                    batch.name_str(s),
                                    None,
                                    if desc.is_empty() { None } else { Some(desc) },
                                    batch.dsq(s),
                                    l,
                                    sv0.nullsc,
                                    sv0.filtersc,
                                    (seq_index_base + s) as i64,
                                );
                                if !matches!(r.outcome, PostOutcome::FailF3) {
                                    if need_per_seq {
                                        to.per_seq[s][3] += 1;
                                    }
                                    to.per_model[g].n_past_fwd += 1;
                                    if let PostOutcome::Hit(h) = r.outcome {
                                        to.hits.push((g, s, *h));
                                    }
                                }
                            }
                        }
                        outs.lock().unwrap().push(to);
                    });
                }
            });
        }
        crate::prof::add(crate::prof::ENGINE, _tw, 1);
        for to in outs.into_inner().unwrap() {
            res.hits.extend(to.hits);
            for (d, s) in res.per_model.iter_mut().zip(&to.per_model) {
                d.merge(s);
            }
            for (d, s) in res.per_seq.iter_mut().zip(&to.per_seq) {
                for k in 0..4 {
                    d[k] += s[k];
                }
            }
        }
        res
    }
}

/// Post-stage item timing for the stage profile (JACKHMMER_FAST_PROFILE=1): longest item, sum.
pub static ITEM_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ITEM_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Build LPT-ordered post tasks `(sv_idx0, Option<sv_idx1>)`: GPU-decoded survivors stay single;
/// CPU-offloaded (`dd.is_none()`) survivors of the same model are paired by descending length so
/// AVX2 workers can execute 2-way `forward_parser_pair` + `backward_parser_pair`.
fn build_post_tasks(co: &CascadeOut, models: &[ModelCtx], batch: &SeqBatch, use_avx2: bool) -> Vec<(usize, Option<usize>)> {
    let mut tasks: Vec<(usize, Option<usize>)> = Vec::with_capacity(co.surv.len());
    let mut cpu_idxs: Vec<usize> = Vec::new();
    for (i, sv) in co.surv.iter().enumerate() {
        if sv.dd.is_none() && use_avx2 {
            cpu_idxs.push(i);
        } else {
            tasks.push((i, None));
        }
    }
    if !cpu_idxs.is_empty() {
        cpu_idxs.sort_unstable_by(|&a, &b| {
            let sa = &co.surv[a];
            let sb = &co.surv[b];
            sa.g.cmp(&sb.g).then_with(|| batch.len[sb.s as usize].cmp(&batch.len[sa.s as usize]))
        });
        let mut k = 0usize;
        while k < cpu_idxs.len() {
            let i0 = cpu_idxs[k];
            if k + 1 < cpu_idxs.len() && co.surv[i0].g == co.surv[cpu_idxs[k + 1]].g {
                tasks.push((i0, Some(cpu_idxs[k + 1])));
                k += 2;
            } else {
                tasks.push((i0, None));
                k += 1;
            }
        }
    }
    tasks.sort_unstable_by(|&(a, _), &(b, _)| {
        let sa = &co.surv[a];
        let sb = &co.surv[b];
        let wa = batch.len[sa.s as usize] * models[sa.g as usize].fb.q;
        let wb = batch.len[sb.s as usize] * models[sb.g as usize].fb.q;
        wb.cmp(&wa)
    });
    tasks
}

#[allow(clippy::too_many_arguments)]
fn run_post_task(
    task: (usize, Option<usize>),
    co: &CascadeOut,
    models: &[ModelCtx],
    cfgs: &[PliConfig],
    batch: &SeqBatch,
    seq_index_base: usize,
    pws: &mut PostWorkspace,
    cur_g: &mut usize,
    bg: &mut Bg,
    fb: &mut Option<crate::fwdback::FbProfile>,
    mut on_f3_pass: impl FnMut(usize, usize, Option<Hit>),
) {
    let load_model = |g: usize, cur_g: &mut usize, bg: &mut Bg, fb: &mut Option<crate::fwdback::FbProfile>| {
        if g != *cur_g {
            let ctx = &models[g];
            *bg = Bg::new();
            bg.set_filter(ctx.m, &ctx.gm.compo);
            *fb = Some(ctx.fb.clone());
            *cur_g = g;
        }
    };
    let finish_one = |sv_idx: usize,
                      src: Decoded<'_>,
                      pws: &mut PostWorkspace,
                      bg: &mut Bg,
                      fb: &mut crate::fwdback::FbProfile,
                      on_f3_pass: &mut dyn FnMut(usize, usize, Option<Hit>)| {
        let sv = &co.surv[sv_idx];
        let (g, s) = (sv.g as usize, sv.s as usize);
        let ctx = &models[g];
        let cfg = &cfgs[g];
        let l = batch.len[s];
        bg.set_length(l);
        fb.reconfig_length(l);
        let desc = batch.desc_str(s);
        let zcfg;
        let pcfg = if cfg.z_set_by_option { cfg } else { zcfg = running_z(cfg, ctx, seq_index_base + s); &zcfg };
        let ti = if crate::prof::enabled() { Some(std::time::Instant::now()) } else { None };
        let r = post_tail(
            pws,
            fb,
            &ctx.gm,
            bg,
            pcfg,
            batch.name_str(s),
            None,
            if desc.is_empty() { None } else { Some(desc) },
            batch.dsq(s),
            l,
            sv.nullsc,
            sv.filtersc,
            (seq_index_base + s) as i64,
            src,
        );
        if let Some(ti) = ti {
            let ns = ti.elapsed().as_nanos() as u64;
            ITEM_MAX.fetch_max(ns, Ordering::Relaxed);
            ITEM_SUM.fetch_add(ns, Ordering::Relaxed);
        }
        if !matches!(r.outcome, PostOutcome::FailF3) {
            let hit = match r.outcome {
                PostOutcome::Hit(h) => Some(*h),
                _ => None,
            };
            on_f3_pass(g, s, hit);
        }
    };

    match task {
        (i0, Some(i1)) => {
            let sv0 = &co.surv[i0];
            let sv1 = &co.surv[i1];
            let g = sv0.g as usize;
            let (s0, s1) = (sv0.s as usize, sv1.s as usize);
            let (l0, l1) = (batch.len[s0], batch.len[s1]);
            load_model(g, cur_g, bg, fb);
            let fb_ref = fb.as_mut().unwrap();
            let ctx = &models[g];
            let cfg = &cfgs[g];
            let tf = crate::prof::start();
            let (sc0, sc1) = forward_parser_pair(
                batch.dsq(s0),
                l0,
                batch.dsq(s1),
                l1,
                fb_ref,
                &mut pws.oxf,
                &mut pws.oxf2,
                &mut pws.dpf2,
            );
            crate::prof::add(crate::prof::FWD, tf, 2);
            let p0 = f3_pass(&ctx.gm, cfg, sc0, sv0.filtersc);
            let p1 = f3_pass(&ctx.gm, cfg, sc1, sv1.filtersc);
            if p0 && p1 {
                let tb = crate::prof::start();
                backward_parser_pair(
                    batch.dsq(s0),
                    l0,
                    batch.dsq(s1),
                    l1,
                    fb_ref,
                    &pws.oxf,
                    &pws.oxf2,
                    &mut pws.oxb,
                    &mut pws.oxb2,
                    &mut pws.dpf2,
                );
                crate::prof::add(crate::prof::BCK, tb, 2);
                finish_one(i0, Decoded::CpuPreFwdBck { fwdsc: sc0 }, pws, bg, fb_ref, &mut on_f3_pass);
                std::mem::swap(&mut pws.oxf, &mut pws.oxf2);
                std::mem::swap(&mut pws.oxb, &mut pws.oxb2);
                finish_one(i1, Decoded::CpuPreFwdBck { fwdsc: sc1 }, pws, bg, fb_ref, &mut on_f3_pass);
            } else {
                if p0 {
                    finish_one(i0, Decoded::CpuPreFwd { fwdsc: sc0 }, pws, bg, fb_ref, &mut on_f3_pass);
                }
                if p1 {
                    std::mem::swap(&mut pws.oxf, &mut pws.oxf2);
                    finish_one(i1, Decoded::CpuPreFwd { fwdsc: sc1 }, pws, bg, fb_ref, &mut on_f3_pass);
                }
            }
        }
        (i0, None) => {
            let sv = &co.surv[i0];
            let (g, s) = (sv.g as usize, sv.s as usize);
            load_model(g, cur_g, bg, fb);
            let fb_ref = fb.as_mut().unwrap();
            let l = batch.len[s];
            let ens: Vec<Ensemble> = co.ens[sv.ens.0 as usize..(sv.ens.0 + sv.ens.1) as usize]
                .iter()
                .map(|e| Ensemble {
                    ireg: e.ireg as usize,
                    jreg: e.jreg as usize,
                    n2: &co.n2[e.n2..e.n2 + (e.jreg - e.ireg + 1) as usize],
                    sp: &co.sp[e.sp..e.sp + e.nsp as usize],
                })
                .collect();
            let src = match sv.dd {
                Some(o) => Decoded::Gpu { fwdsc: sv.fwdsc, dd: &co.dd[o..o + 3 * (l + 1)], ens: &ens },
                None => Decoded::Cpu,
            };
            finish_one(i0, src, pws, bg, fb_ref, &mut on_f3_pass);
        }
    }
}

impl Engine {
    /// CPU post stage of the GPU path: domain definition onward for the cascade's survivors
    /// (or the whole post-Viterbi tail for comparisons the GPU handed back).
    pub fn post(&self, models: &[ModelCtx], cfgs: &[PliConfig], batch: &SeqBatch, seq_index_base: usize, co: &CascadeOut) -> PairResults {
        let g_n = models.len();
        let s_n = batch.n();
        let tasks = build_post_tasks(co, models, batch, self.isa >= Isa::Avx2);
        let n_items = tasks.len();
        let next = AtomicUsize::new(0);
        let outs: Mutex<Vec<ThreadOut>> = Mutex::new(Vec::new());
        let nthreads = self.threads.min(n_items).max(1);
        let _tw = crate::prof::start();
        std::thread::scope(|sc| {
            let tasks = &tasks;
            for _ in 0..nthreads {
                sc.spawn(|| {
                    crate::simd::hmmer_fp_init();
                    let mut to = ThreadOut { hits: Vec::new(), per_model: vec![PipelineStats::default(); g_n], per_seq: vec![[0u32; 4]; s_n] };
                    let mut pws = PostWorkspace::new(cfgs[0].seed);
                    let mut cur_g = usize::MAX;
                    let mut bg = Bg::new();
                    let mut fb = None;
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_items {
                            break;
                        }
                        let task = tasks[idx];
                        let is_cpu = co.surv[task.0].dd.is_none();
                        run_post_task(task, co, models, cfgs, batch, seq_index_base, &mut pws, &mut cur_g, &mut bg, &mut fb, |g, s, hit| {
                            if is_cpu {
                                to.per_seq[s][3] += 1;
                                to.per_model[g].n_past_fwd += 1;
                            }
                            if let Some(h) = hit {
                                to.hits.push((g, s, h));
                            }
                        });
                    }
                    outs.lock().unwrap().push(to);
                });
            }
        });
        crate::prof::add(crate::prof::ENGINE, _tw, 1);
        let mut res = PairResults { hits: Vec::new(), per_model: co.per_model.clone(), per_seq: co.per_seq.clone() };
        for to in outs.into_inner().unwrap() {
            res.hits.extend(to.hits);
            for (d, s) in res.per_model.iter_mut().zip(&to.per_model) {
                d.merge(s);
            }
            for (d, s) in res.per_seq.iter_mut().zip(&to.per_seq) {
                for k in 0..4 {
                    d[k] += s[k];
                }
            }
        }
        res
    }

    /// Persistent-pool streaming GPU->CPU post stage for an entire hmmsearch model group.
    /// Eliminates per-batch thread-join barriers: `feed` runs on the caller/producer thread,
    /// pushing each batch's `(SeqBatch, CascadeOut)` into a bounded backlog (max 2 active batches)
    /// while `self.threads` persistent CPU workers drain survivors continuously across batches.
    pub fn post_stream<F>(
        &self,
        models: &[ModelCtx],
        cfgs: &[PliConfig],
        feed: F,
    ) -> (Vec<(usize, Hit)>, Vec<PipelineStats>)
    where
        F: FnOnce(&mut dyn FnMut(Arc<SeqBatch>, CascadeOut, f64)),
    {
        struct BatchJob {
            batch: Arc<SeqBatch>,
            co: CascadeOut,
            tasks: Vec<(usize, Option<usize>)>,
            next: AtomicUsize,
            rem: AtomicUsize,
        }
        struct Queue {
            active: VecDeque<Arc<BatchJob>>,
            inflight: usize,
            last_done: Option<std::time::Instant>,
            closed: bool,
        }
        let g_n = models.len();
        let use_avx2 = self.isa >= Isa::Avx2;
        let state = (
            Mutex::new(Queue { active: VecDeque::new(), inflight: 0, last_done: None, closed: false }),
            Condvar::new(),
        );
        let merged_stats: Mutex<Vec<PipelineStats>> = Mutex::new(vec![PipelineStats::default(); g_n]);
        let outs: Mutex<Vec<(Vec<(usize, Hit)>, Vec<PipelineStats>)>> = Mutex::new(Vec::new());
        let nthreads = self.threads.max(1);
        let _tw = crate::prof::start();

        std::thread::scope(|sc| {
            for _ in 0..nthreads {
                sc.spawn(|| {
                    crate::simd::hmmer_fp_init();
                    let mut hits: Vec<(usize, Hit)> = Vec::new();
                    let mut per_model = vec![PipelineStats::default(); g_n];
                    let mut pws = PostWorkspace::new(cfgs[0].seed);
                    let mut cur_g = usize::MAX;
                    let mut bg = Bg::new();
                    let mut fb = None;
                    let mut cur_job: Option<Arc<BatchJob>> = None;
                    loop {
                        let (job, task) = loop {
                            if let Some(j) = &cur_job {
                                let k = j.next.fetch_add(1, Ordering::Relaxed);
                                if k < j.tasks.len() {
                                    break (j.clone(), j.tasks[k]);
                                }
                                drop(cur_job.take());
                            }
                            let (lk, cv) = &state;
                            let mut q = lk.lock().unwrap();
                            loop {
                                while let Some(front) = q.active.front() {
                                    if front.next.load(Ordering::Relaxed) >= front.tasks.len() {
                                        q.active.pop_front();
                                    } else {
                                        break;
                                    }
                                }
                                if let Some(front) = q.active.front() {
                                    cur_job = Some(front.clone());
                                    break;
                                }
                                if q.closed {
                                    outs.lock().unwrap().push((hits, per_model));
                                    return;
                                }
                                q = cv.wait(q).unwrap();
                            }
                        };
                        let is_cpu = job.co.surv[task.0].dd.is_none();
                        run_post_task(
                            task,
                            &job.co,
                            models,
                            cfgs,
                            &job.batch,
                            job.batch.first_index,
                            &mut pws,
                            &mut cur_g,
                            &mut bg,
                            &mut fb,
                            |g, _s, hit| {
                                if is_cpu {
                                    per_model[g].n_past_fwd += 1;
                                }
                                if let Some(h) = hit {
                                    hits.push((g, h));
                                }
                            },
                        );
                        if job.rem.fetch_sub(1, Ordering::AcqRel) == 1 {
                            let (lk, cv) = &state;
                            let mut q = lk.lock().unwrap();
                            q.inflight -= 1;
                            if q.inflight == 0 {
                                q.last_done = Some(std::time::Instant::now());
                            }
                            cv.notify_all();
                        }
                    }
                });
            }

            let mut pushed = 0usize;
            let mut push = |batch: Arc<SeqBatch>, co: CascadeOut, t_casc: f64| {
                {
                    let mut ms = merged_stats.lock().unwrap();
                    for (d, s) in ms.iter_mut().zip(&co.per_model) {
                        d.merge(s);
                    }
                }
                let tasks = build_post_tasks(&co, models, &batch, use_avx2);
                let n = tasks.len();
                if n == 0 {
                    if pushed > 0 {
                        crate::gpupipe::balance(t_casc, t_casc * 0.25);
                    }
                    return;
                }
                let job = Arc::new(BatchJob {
                    batch,
                    co,
                    tasks,
                    next: AtomicUsize::new(0),
                    rem: AtomicUsize::new(n),
                });
                let (lk, cv) = &state;
                let t_arr = std::time::Instant::now();
                let mut q = lk.lock().unwrap();
                let inflight_before = q.inflight;
                let last_done = q.last_done;
                while q.inflight >= 2 {
                    q = cv.wait(q).unwrap();
                }
                let t_wait = t_arr.elapsed().as_secs_f64();
                q.inflight += 1;
                q.last_done = None;
                q.active.push_back(job);
                cv.notify_all();
                drop(q);
                // Closed-loop GPU/CPU balance from measured CPU idle/wait time (skip batch 0).
                if pushed > 0 {
                    if inflight_before >= 2 {
                        crate::gpupipe::balance(t_casc, t_casc + t_wait + 0.05 * t_casc);
                    } else if inflight_before == 0 {
                        let t_idle = last_done.map(|d| t_arr.saturating_duration_since(d).as_secs_f64()).unwrap_or(0.0);
                        let t_post_est = (t_casc - t_idle).max(t_casc * 0.15);
                        crate::gpupipe::balance(t_casc, t_post_est);
                    }
                }
                pushed += 1;
            };
            feed(&mut push);
            {
                let (lk, cv) = &state;
                let mut q = lk.lock().unwrap();
                q.closed = true;
                cv.notify_all();
            }
        });
        crate::prof::add(crate::prof::ENGINE, _tw, 1);

        let mut all_hits = Vec::new();
        let mut all_stats = merged_stats.into_inner().unwrap();
        for (hs, pm) in outs.into_inner().unwrap() {
            all_hits.extend(hs);
            for (d, s) in all_stats.iter_mut().zip(&pm) {
                d.merge(s);
            }
        }
        (all_hits, all_stats)
    }
}

/// C keeps a hit only if it is reportable under the running Z (targets compared so far:
/// p7_pli_NewSeq / p7_pli_NewModel). This shapes only the non-reported tail of the hit list
/// (column widths). Serial semantics: deterministic for any thread count.
fn running_z(cfg: &PliConfig, ctx: &ModelCtx, seq_global_idx: usize) -> PliConfig {
    let mut z = cfg.clone();
    z.z = match cfg.mode {
        Mode::Search => (seq_global_idx + 1) as f64,
        Mode::Scan => (ctx.idx + 1) as f64,
    };
    z
}

/// GPU SSV for every (model, sequence) pair whose model fits the kernel; returns xe per pair
/// (row-major [model][seq]), None for models left to the CPU.
fn gpu_ssv(gpu: &Gpu, models: &[ModelCtx], batch: &SeqBatch) -> Vec<Option<Xe>> {
    let n = batch.n();
    let mut tabs = Vec::new();
    let mut moff = Vec::new();
    let mut ps = Vec::new();
    let mut gidx = Vec::new();
    for (g, c) in models.iter().enumerate() {
        let (t, p) = crate::cuda::gpu_table(&c.msv);
        if p > GPU_MAX_P {
            continue;
        }
        moff.push(tabs.len() as i64);
        tabs.extend_from_slice(&t);
        ps.push(p);
        gidx.push(g);
    }
    let mut xe = vec![None; models.len() * n];
    if gidx.is_empty() || n == 0 {
        return xe;
    }
    gpu.upload_models(&tabs, &moff, &ps).unwrap_or_else(|e| panic!("GPU model upload failed: {e}"));
    let soff: Vec<i64> = batch.off.iter().map(|&o| o as i64).collect();
    let slen: Vec<i32> = batch.len.iter().map(|&l| l as i32).collect();
    let mut out = vec![0i16; gidx.len() * n];
    gpu.ssv_cross(&batch.dsq, &soff, &slen, gidx.len(), &mut out).unwrap_or_else(|e| panic!("GPU SSV failed: {e}"));
    for (j, &g) in gidx.iter().enumerate() {
        for s in 0..n {
            xe[g * n + s] = Some(models[g].msv.xe_from_signed(out[j * n + s]));
        }
    }
    xe
}
