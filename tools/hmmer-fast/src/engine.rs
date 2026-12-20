//! Parallel comparison engine: runs the full p7_Pipeline for every (model, sequence) pair of
//! a model group x sequence batch, on CPU threads with an optional GPU SSV stage.
//!
//! Threads pull work items (model, sequence range) from an atomic counter and block only on
//! thread join; there are no spin barriers, so oversubscribed runs (`taskset -c 0 ... --cpu 8`)
//! finish promptly.

use crate::bg::Bg;
use crate::cuda::Gpu;
use crate::filter::{run_filters, FilterWorkspace, Survivor};
use crate::model::ModelCtx;
use crate::msv::Xe;
use crate::pipeline::{Mode, PliConfig};
use crate::domaindef::Ensemble;
use crate::gpupipe::CascadeOut;
use crate::post::{post_tail, post_viterbi, Decoded, PostOutcome, PostWorkspace};
use crate::seqio::SeqBatch;
use crate::simd::Isa;
use crate::types::{Hit, PipelineStats};
use crate::vit::Target;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// Bounds the full DP matrices (region Forward, envelope rescoring) that post threads hold at
/// once: survivors whose matrices could exceed DP_GATE_MIN wait while other such survivors hold
/// more than dp_gate_cap() in total (one is always admitted). A waiting thread blocks on a condvar;
/// it never holds a pass while waiting, so there is no deadlock and no spinning.
static DP_USED: Mutex<usize> = Mutex::new(0);
static DP_CV: Condvar = Condvar::new();
const DP_GATE_MIN: usize = 4 << 20;

/// DP_GATE_CAP: 96 MB; HMMER_FAST_DP_MB overrides.
fn dp_gate_cap() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HMMER_FAST_DP_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(96) << 20)
}

struct DpPass(usize);

fn dp_admit(l: usize, q: usize) -> Option<DpPass> {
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

        // Work items: (model, sequence range), ~32 per thread (small items keep the end-of-batch
        // straggler short when a group has few models), ranges of similar residue counts.
        let total_res: usize = batch.len.iter().sum();
        let want_ranges = (self.threads * 32).div_ceil(g_n.max(1)).max(1);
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
        let n_items = g_n * ranges.len();
        let _tw = crate::prof::start();
        let next = AtomicUsize::new(0);
        let outs: Mutex<Vec<ThreadOut>> = Mutex::new(Vec::new());
        let nthreads = self.threads.min(n_items).max(1);
        std::thread::scope(|sc| {
            for _ in 0..nthreads {
                sc.spawn(|| {
                    crate::simd::hmmer_fp_init();
                    let mut to = ThreadOut {
                        hits: Vec::new(),
                        per_model: vec![PipelineStats::default(); g_n],
                        per_seq: vec![[0u32; 4]; s_n],
                    };
                    let mut fws = FilterWorkspace::default();
                    let mut pws = PostWorkspace::new(cfgs[0].seed);
                    let mut surv: Vec<Survivor> = Vec::new();
                    let mut xe_buf: Vec<Xe> = Vec::new();
                    let mut cur_g = usize::MAX;
                    let mut bg = Bg::new();
                    let mut fb = None;
                    loop {
                        let it = next.fetch_add(1, Ordering::Relaxed);
                        if it >= n_items {
                            break;
                        }
                        // model-major item order: consecutive items share a model's tables
                        let (g, r) = (it / ranges.len(), it % ranges.len());
                        let (a, b) = ranges[r];
                        let ctx = &models[g];
                        let cfg = &cfgs[g];
                        if g != cur_g {
                            bg = Bg::new();
                            bg.set_filter(ctx.m, &ctx.gm.compo);
                            fb = Some(ctx.fb.clone());
                            cur_g = g;
                        }
                        let fb = fb.as_mut().unwrap();
                        let xe = match gpu_xe {
                            Some(v) if v[g * s_n + a].is_some() => {
                                xe_buf.clear();
                                xe_buf.extend(v[g * s_n + a..g * s_n + b].iter().map(|x| x.unwrap()));
                                Some(&xe_buf[..])
                            }
                            _ => None,
                        };
                        surv.clear();
                        let mut fst = PipelineStats::default();
                        run_filters(ctx, &mut bg, cfg, self.isa, &targets[a..b], xe, &mut fst, &mut fws, &mut surv);
                        for (t, &lv) in fws.level.iter().enumerate() {
                            let ps = &mut to.per_seq[a + t];
                            ps[0] += (lv >= 1) as u32;
                            ps[1] += (lv >= 2) as u32;
                            ps[2] += (lv >= 3) as u32;
                        }
                        let pm = &mut to.per_model[g];
                        pm.n_past_msv += fst.n_past_msv;
                        pm.n_past_bias += fst.n_past_bias;
                        pm.n_past_vit += fst.n_past_vit;
                        for sv in &surv {
                            let s = a + sv.t;
                            let l = batch.len[s];
                            bg.set_length(l);
                            fb.reconfig_length(l);
                            let desc = &batch.descs[s];
                            // C keeps a hit only if it is reportable under the running Z
                            // (targets compared so far: p7_pli_NewSeq / p7_pli_NewModel). This
                            // shapes only the non-reported tail of the hit list (column widths).
                            // Serial semantics: deterministic for any thread count.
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
                            let _pass = dp_admit(l, fb.q);
                            let r = post_viterbi(
                                &mut pws,
                                fb,
                                &ctx.gm,
                                &bg,
                                pcfg,
                                &batch.names[s],
                                None,
                                if desc.is_empty() { None } else { Some(desc.as_str()) },
                                batch.dsq(s),
                                l,
                                sv.nullsc,
                                sv.filtersc,
                                (seq_index_base + s) as i64,
                            );
                            if matches!(r.outcome, PostOutcome::FailF3) {
                                continue;
                            }
                            to.per_seq[s][3] += 1;
                            to.per_model[g].n_past_fwd += 1;
                            if let PostOutcome::Hit(h) = r.outcome {
                                to.hits.push((g, s, *h));
                            }
                        }
                    }
                    outs.lock().unwrap().push(to);
                });
            }
        });
        crate::prof::add(crate::prof::ENGINE, _tw, 1);
        let mut res = PairResults {
            hits: Vec::new(),
            per_model: vec![PipelineStats::default(); g_n],
            per_seq: vec![[0u32; 4]; s_n],
        };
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

/// Post-stage item timing for the stage profile (HMMER_FAST_PROFILE=1): longest item, sum.
pub static ITEM_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ITEM_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Engine {
    /// CPU post stage of the GPU path: domain definition onward for the cascade's survivors
    /// (or the whole post-Viterbi tail for comparisons the GPU handed back).
    pub fn post(&self, models: &[ModelCtx], cfgs: &[PliConfig], batch: &SeqBatch, seq_index_base: usize, co: &CascadeOut) -> PairResults {
        let g_n = models.len();
        let s_n = batch.n();
        let n_items = co.surv.len();
        let next = AtomicUsize::new(0);
        let outs: Mutex<Vec<ThreadOut>> = Mutex::new(Vec::new());
        let nthreads = self.threads.min(n_items).max(1);
        let _tw = crate::prof::start();
        std::thread::scope(|sc| {
            for _ in 0..nthreads {
                sc.spawn(|| {
                    crate::simd::hmmer_fp_init();
                    let mut to = ThreadOut { hits: Vec::new(), per_model: vec![PipelineStats::default(); g_n], per_seq: vec![[0u32; 4]; s_n] };
                    let mut pws = PostWorkspace::new(cfgs[0].seed);
                    let mut cur_g = usize::MAX;
                    let mut bg = Bg::new();
                    let mut fb = None;
                    loop {
                        let it = next.fetch_add(1, Ordering::Relaxed);
                        if it >= n_items {
                            break;
                        }
                        let sv = &co.surv[it];
                        let (g, s) = (sv.g as usize, sv.s as usize);
                        let ctx = &models[g];
                        let cfg = &cfgs[g];
                        if g != cur_g {
                            bg = Bg::new();
                            bg.set_filter(ctx.m, &ctx.gm.compo);
                            fb = Some(ctx.fb.clone());
                            cur_g = g;
                        }
                        let fb = fb.as_mut().unwrap();
                        let l = batch.len[s];
                        bg.set_length(l);
                        fb.reconfig_length(l);
                        let desc = &batch.descs[s];
                        let zcfg;
                        let pcfg = if cfg.z_set_by_option { cfg } else { zcfg = running_z(cfg, ctx, seq_index_base + s); &zcfg };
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
                        let ti = std::time::Instant::now();
                        let _pass = dp_admit(l, fb.q);
                        let r = post_tail(
                            &mut pws,
                            fb,
                            &ctx.gm,
                            &bg,
                            pcfg,
                            &batch.names[s],
                            None,
                            if desc.is_empty() { None } else { Some(desc.as_str()) },
                            batch.dsq(s),
                            l,
                            sv.nullsc,
                            sv.filtersc,
                            (seq_index_base + s) as i64,
                            src,
                        );
                        drop(_pass);
                        if crate::prof::enabled() {
                            let ns = ti.elapsed().as_nanos() as u64;
                            ITEM_MAX.fetch_max(ns, Ordering::Relaxed);
                            ITEM_SUM.fetch_add(ns, Ordering::Relaxed);
                        }
                        if matches!(r.outcome, PostOutcome::FailF3) {
                            continue;
                        }
                        if sv.dd.is_none() {
                            to.per_seq[s][3] += 1;
                            to.per_model[g].n_past_fwd += 1;
                        }
                        if let PostOutcome::Hit(h) = r.outcome {
                            to.hits.push((g, s, *h));
                        }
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
