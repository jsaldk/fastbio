//! hhsearch / hhblits driver: port of `HHblits::run` (hhblits.cpp), the Viterbi runner
//! (hhviterbirunner.cpp) with the first pass on GPU or AVX-512/AVX2, and the app `main`.
//!
//! Upstream state that leaks between stages is modelled explicitly:
//! - `pb` (the global background) is overwritten by every `.hhm` read; we carry one value
//!   and update it in upstream order after each batch of template reads.
//! - `previous_hits` / `premerged_hits` are `Hash<Hit>`s whose iteration order matters.
//! - `HitList` carries the process-wide `rand()` state used by its quicksort.

use crate::alignment::{Alignment, MergeHit};
use crate::cli::{self, CliError};
use crate::crf::CrfEngine;
use crate::ffindex::{DbEntry, DbKind, HHblitsDatabase};
use crate::gpu::{self, Cuda};
use crate::hhm;
use crate::hhr::{self, DisplaySeqs, HhrHit, HhrQuery};
use crate::hit::{Hit, HitList};
use crate::hmm::Hmm;
use crate::matrices::SubstMatrices;
use crate::params::{Mode, Parameters, MINCOLS_REALIGN};
use crate::pass1::{self, DpParams, KTemplate};
use crate::posterior::{self, RealignTemplates};
use crate::prefilter::{std_sort, Cs219Lib, Prefilter};
use crate::pseudo;
use crate::uhash::UHash;
use crate::util;
use crate::viterbi::{self, ExcludedPath, EARLY_STOP_BLOCK};
use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

/// `MAXSEQDIS` (hhdecl.h): display capacity of query/template HMMs in hhsearch/hhblits.
const MAXSEQDIS: usize = 10238;

/// Templates per GPU launch in pass 1 (CPU preparation of the next chunk overlaps the launch).
const GPU_CHUNK: usize = 1024;
/// Templates per CPU chunk in pass 1 (bounds peak RSS on large hhsearch databases).
const CPU_CHUNK: usize = 512;
/// `--device auto` uses the GPU for a pass-1 block above this many DP cells per CPU worker
/// (about 0.25 s of AVX2 work per worker).
const AUTO_GPU_CELLS_PER_WORKER: f64 = 2.0e7;
/// `--device auto` starts loading CUDA up front for hhsearch from this many database
/// templates per CPU worker (about `AUTO_GPU_CELLS_PER_WORKER` for typical lengths).
const AUTO_PREWARM_TEMPLATES_PER_WORKER: f64 = 250.0;

/// `use_global_weights` the Viterbi runner passes to `getTemplateHMM` (hhviterbirunner.cpp).
const RUNNER_WG: bool = true;

/// One database entry known to this run (index = `Hit::entry`).
struct Entry {
    db: usize,
    e: DbEntry,
    name: String,
}

/// Wall-clock stage timings, printed with `-v 3` or `HHSUITE_FAST_TIMING=1`.
#[derive(Default)]
struct Timing {
    stages: Vec<(String, f64)>,
}

impl Timing {
    fn add(&mut self, name: &str, t0: Instant) {
        self.stages.push((name.to_string(), t0.elapsed().as_secs_f64()));
    }
}

pub struct Search<'a> {
    pub par: Parameters,
    m: SubstMatrices,
    dbs: Vec<HHblitsDatabase>,
    prefilters: Vec<Prefilter>,
    entries: Vec<Entry>,
    by_key: HashMap<(usize, DbKind, usize), usize>,
    /// upstream's global background `pb`
    pb: [f32; 20],
    /// `--device`; the backend itself is resolved lazily (see `gpu()`)
    device: String,
    _a: std::marker::PhantomData<&'a ()>,
    engine_hhm: Option<&'static CrfEngine>,
    engine_prefilter: Option<&'static CrfEngine>,
    timing: Timing,
    // run state (HHblits members)
    pub q: Hmm,
    pub q_tmp: Hmm,
    pub qali: Alignment,
    /// `Qali_allseqs` (`-all`): the query alignment with every sequence kept, plus each merged
    /// template before filtering; written instead of `qali` by `-oa3m`
    pub qali_allseqs: Option<Alignment>,
    pub hitlist: HitList,
    previous_hits: UHash<Hit>,
    premerged_hits: UHash<()>,
    alis: Vec<(i32, Alignment)>,
}

fn crf_engine(par: &Parameters) -> Option<&'static CrfEngine> {
    if par.nocontxt {
        return None;
    }
    if par.clusterfile.is_empty() {
        Some(CrfEngine::default_engine())
    } else {
        Some(Box::leak(Box::new(CrfEngine::from_file(&par.clusterfile))))
    }
}

/// Upstream's `Hash` key for a hit: `<file>__<irep>`.
fn hit_key(h: &Hit) -> String {
    format!("{}__{}", h.file, h.irep)
}

impl<'a> Search<'a> {
    pub fn new(mut par: Parameters) -> Search<'a> {
        let m = SubstMatrices::new(par.matrix);
        let dbs: Vec<HHblitsDatabase> = par.db_bases.iter().map(|b| HHblitsDatabase::open(b, true)).collect();
        if dbs.is_empty() {
            panic!("no database given (-d)");
        }
        par.dbsize = match par.mode {
            Mode::HHsearch => dbs.iter().map(|d| d.hhsearch_dbsize()).sum::<usize>() as i32,
            _ => dbs.iter().map(|d| d.hhblits_dbsize()).sum::<usize>() as i32,
        };
        let prefilters = if par.prefilter {
            dbs.iter().map(|d| Prefilter::new(Cs219Lib::builtin(), d.cs219())).collect()
        } else {
            Vec::new()
        };
        // Start the CUDA load early when the GPU will likely be used: always for --device cuda;
        // for auto only when hhsearch aligns enough templates per worker in pass 1 (hhblits
        // aligns prefiltered blocks, which load the backend on demand if they are big enough).
        let per_worker = par.dbsize as f64 / util::workers() as f64;
        if par.device == "cuda" || (par.device == "auto" && par.mode == Mode::HHsearch && per_worker >= AUTO_PREWARM_TEMPLATES_PER_WORKER) {
            gpu::prewarm(&par.device);
        }
        let engine = crf_engine(&par);
        let pb = m.pb;
        Search {
            m,
            dbs,
            prefilters,
            entries: Vec::new(),
            by_key: HashMap::new(),
            pb,
            device: par.device.clone(),
            _a: std::marker::PhantomData,
            engine_hhm: engine,
            engine_prefilter: engine,
            timing: Timing::default(),
            q: Hmm::with_len(0),
            q_tmp: Hmm::with_len(0),
            qali: Alignment::empty(&par),
            qali_allseqs: None,
            hitlist: HitList::new(),
            previous_hits: UHash::new(1631),
            premerged_hits: UHash::new(1631),
            alis: Vec::new(),
            par,
        }
    }

    fn register(&mut self, db: usize, es: Vec<DbEntry>) -> Vec<usize> {
        es.into_iter()
            .map(|e| {
                let key = (db, e.kind, e.index);
                if let Some(&id) = self.by_key.get(&key) {
                    // same entry selected again (new round): keep the latest sequence_length
                    self.entries[id].e = e;
                    return id;
                }
                let name = self.dbs[db].entry_name(&e).to_string();
                self.entries.push(Entry { db, e, name });
                let id = self.entries.len() - 1;
                self.by_key.insert(key, id);
                id
            })
            .collect()
    }

    /// The CUDA backend for `--device`, waiting for the background load if it is still
    /// running. `--device cuda` without a usable GPU is a fatal error.
    fn gpu(&self) -> Option<&'static Cuda> {
        match gpu::select(&self.device) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("ERROR: --device {}: {e}", self.device);
                std::process::exit(1);
            }
        }
    }

    /// Whether pass 1 over `blk` should run the chunked GPU pipeline: the backend is loaded,
    /// or is still loading (then the GPU stage waits for it; if it fails under `auto` the
    /// chunks run on the CPU kernel, with identical results). `auto` only takes the GPU when
    /// the block is big enough to repay the GPU start-up (a few hundred ms): more than
    /// `AUTO_GPU_CELLS_PER_WORKER` DP cells per CPU worker.
    fn gpu_pipeline(&self, lq: usize, blk: &[usize]) -> bool {
        match self.device.as_str() {
            "cpu" => return false,
            "cuda" => return true, // gpu() turns a missing backend into a fatal error
            _ if gpu::loaded() == Some(false) => return false,
            _ => {}
        }
        let cells: f64 = blk.iter().map(|&id| self.entries[id].e.sequence_length.max(0) as f64).sum::<f64>() * lq as f64;
        cells / util::workers() as f64 > AUTO_GPU_CELLS_PER_WORKER
    }

    fn entry_data(&self, id: usize) -> &[u8] {
        let ent = &self.entries[id];
        self.dbs[ent.db].entry_data(&ent.e)
    }

    /// `getTemplateHMM` + `PrepareTemplateHMM` for many entries on all workers. Each read
    /// starts from `pb0`; `.hhm` reads overwrite their copy with the file's NULL line, which
    /// that template's preparation then uses (as upstream's global). Returns the templates
    /// and the `pb` left behind by the last `.hhm` read in `ids` order.
    fn load_prepared(&self, q: &Hmm, ids: &[usize], linear: bool, wg: bool) -> (Vec<Hmm>, Option<[f32; 20]>) {
        let pb0 = self.pb;
        let slots: Vec<(Hmm, [f32; 20], bool)> = util::par_map(ids.len(), 2, |k| {
            let id = ids[k];
            let mut pb = pb0;
            let (mut t, fmt) = hhm::template_from_entry(&self.par, self.entry_data(id), &self.entries[id].name, wg, &mut pb, &self.m);
            pseudo::prepare_template_hmm(&self.par, q, &mut t, fmt, linear, &self.m, &pb);
            (t, pb, self.entries[id].e.kind == DbKind::Hhm)
        });
        let mut last_pb = None;
        let ts = slots
            .into_iter()
            .map(|s| {
                let (t, pb, is_hhm) = s;
                if is_hhm {
                    last_pb = Some(pb);
                }
                t
            })
            .collect();
        (ts, last_pb)
    }

    /// Read + prepare the block's templates and run pass 1 on them. With a GPU, templates are
    /// prepared in chunks on the CPU workers while the GPU aligns the previous chunk.
    /// Returns templates and results in `blk` order, the last `.hhm` pb, and the CPU-side
    /// load time and the DP time (seconds).
    #[allow(clippy::type_complexity)]
    fn pass1_block(
        &self,
        q: &Hmm,
        qprof: &crate::viterbi_simd::QProfile,
        blk: &[usize],
        dp: DpParams,
    ) -> (Vec<Hmm>, Vec<crate::viterbi_simd::VitOut>, Option<[f32; 20]>, f64, f64) {
        let pipeline = self.gpu_pipeline(q.l, blk);
        let chunk = if pipeline { GPU_CHUNK } else { blk.len().max(1) };
        let mut ts_all: Vec<Hmm> = Vec::with_capacity(blk.len());
        let mut outs_all = Vec::with_capacity(blk.len());
        let mut last_pb = None;
        let (mut t_load, mut t_dp) = (0f64, 0f64);
        if !pipeline {
            let t0 = Instant::now();
            let (ts, lpb) = self.load_prepared(q, blk, false, RUNNER_WG);
            t_load += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let kts: Vec<KTemplate> = util::par_map(ts.len(), 16, |k| KTemplate::from_hmm(&ts[k]));
            let views: Vec<_> = kts.iter().map(|k| k.view()).collect();
            let outs = pass1::run(qprof, &views, dp, None);
            t_dp += t0.elapsed().as_secs_f64();
            return (ts, outs, lpb, t_load, t_dp);
        }
        std::thread::scope(|sc| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<KTemplate>>(1);
            let dev = sc.spawn(move || {
                let mut res = Vec::new();
                let mut busy = 0f64;
                let mut gpu = None;
                for (n, kts) in rx.into_iter().enumerate() {
                    if n == 0 {
                        gpu = self.gpu();
                    }
                    let t0 = Instant::now();
                    let views: Vec<_> = kts.iter().map(|k| k.view()).collect();
                    res.push(pass1::run(qprof, &views, dp, gpu));
                    busy += t0.elapsed().as_secs_f64();
                }
                (res, busy)
            });
            for ch in blk.chunks(chunk) {
                let t0 = Instant::now();
                let (ts, lpb) = self.load_prepared(q, ch, false, RUNNER_WG);
                if lpb.is_some() {
                    last_pb = lpb;
                }
                let kts: Vec<KTemplate> = util::par_map(ts.len(), 16, |k| KTemplate::from_hmm(&ts[k]));
                t_load += t0.elapsed().as_secs_f64();
                ts_all.extend(ts);
                tx.send(kts).expect("GPU worker stopped");
            }
            drop(tx);
            let (res, busy) = dev.join().expect("GPU worker panicked");
            for r in res {
                outs_all.extend(r);
            }
            t_dp = busy;
        });
        (ts_all, outs_all, last_pb, t_load, t_dp)
    }

    /// Port of `ViterbiRunner::alignment`: first pass on the selected engine, then up to
    /// `altali - 1` passes with excluded cells (upstream batching of 8, scalar kernel).
    fn viterbi_runner(&mut self, q: &Hmm, ids: &[usize]) -> Vec<Hit> {
        let par = &self.par;
        if !par.loc {
            panic!("global alignment mode (-glob) is not supported");
        }
        let seq_len: Vec<i32> = self.entries.iter().map(|e| e.e.sequence_length).collect();
        let qprof = pass1::query_profile(q);
        let dp = DpParams { local: par.loc, shift: par.shift, pen_q: par.egq, pen_t: par.egt };
        let mut ret: Vec<Hit> = Vec::new();
        let mut to_align: Vec<usize> = ids.to_vec();
        let mut excluded: HashMap<usize, Vec<ExcludedPath>> = HashMap::new();
        let mut kept: HashMap<usize, Hmm> = HashMap::new();
        let mut pb_after: Option<[f32; 20]> = None;
        for alignment in 0..par.altali {
            let all = to_align.len();
            let early = alignment == 0 && par.early_stopping_filter;
            let block = if early {
                EARLY_STOP_BLOCK
            } else if alignment == 0 && !self.gpu_pipeline(q.l, &to_align[..all]) {
                CPU_CHUNK
            } else {
                all
            };
            let mut start = 0usize;
            while start < all {
                let size = (all - start).min(block);
                std_sort(&mut to_align[start..start + size], |a, b| seq_len[*a] > seq_len[*b]);
                let blk: Vec<usize> = to_align[start..start + size].to_vec();
                let block_hits: Vec<(Hit, Option<Hmm>)> = if alignment == 0 {
                    let t0 = Instant::now();
                    let pipe = self.gpu_pipeline(q.l, &blk);
                    let (ts, outs, lpb, t_load, t_dp) = self.pass1_block(q, &qprof, &blk, dp);
                    if lpb.is_some() {
                        pb_after = lpb;
                    }
                    self.timing.stages.push(("templates: read + prepare".into(), t_load));
                    self.timing.stages.push((
                        if pipe && self.gpu().is_some() { "viterbi pass 1 (cuda, overlapped)" } else { "viterbi pass 1 (simd)" }.into(),
                        t_dp,
                    ));
                    self.timing.add("pass 1 block wall", t0);
                    let t0 = Instant::now();
                    let smin = par.smin;
                    let altali = par.altali;
                    let mut pairs: Vec<(Hmm, crate::viterbi_simd::VitOut)> = ts.into_iter().zip(outs).collect();
                    let mut built: Vec<(Hit, Option<Hmm>)> = Vec::with_capacity(blk.len());
                    if util::workers() <= 1 || blk.len() < 8 {
                        for (k, (t, vo)) in pairs.into_iter().enumerate() {
                            let id = blk[k];
                            let hit = viterbi::hit_from_vitout(par, q, &t, id, &self.entries[id].name, vo);
                            let keep = altali > 1 && hit.score > smin;
                            built.push((hit, if keep { Some(t) } else { None }));
                        }
                    } else {
                        let entries = &self.entries;
                        let blk_ref = &blk;
                        let chunks: Vec<Vec<(Hit, Option<Hmm>)>> = {
                            let chunk = pairs.len().div_ceil(util::workers()).max(8);
                            std::thread::scope(|sc| {
                                let hs: Vec<_> = pairs
                                    .chunks_mut(chunk)
                                    .enumerate()
                                    .map(|(ci, ch)| {
                                        let base = ci * chunk;
                                        sc.spawn(move || {
                                            ch.iter_mut()
                                                .enumerate()
                                                .map(|(j, (t, vo))| {
                                                    let id = blk_ref[base + j];
                                                    let vo = std::mem::take(vo);
                                                    let hit = viterbi::hit_from_vitout(par, q, t, id, &entries[id].name, vo);
                                                    let keep = altali > 1 && hit.score > smin;
                                                    (hit, if keep { Some(std::mem::replace(t, Hmm::with_len(0))) } else { None })
                                                })
                                                .collect()
                                        })
                                    })
                                    .collect();
                                hs.into_iter().map(|h| h.join().expect("worker thread panicked")).collect()
                            })
                        };
                        for c in chunks {
                            built.extend(c);
                        }
                    }
                    self.timing.add("viterbi pass 1: backtrace scores", t0);
                    built
                } else {
                    let t0 = Instant::now();
                    let kts: Vec<KTemplate> = util::par_map(blk.len(), 16, |k| KTemplate::from_hmm(&kept[&blk[k]]));
                    let views: Vec<_> = kts.iter().map(|k| k.view()).collect();
                    let exs: Vec<&[ExcludedPath]> = blk.iter().map(|id| excluded.get(id).map(|v| v.as_slice()).unwrap_or(&[])).collect();
                    let mut outs = pass1::run_cpu_cell_off(&qprof, &views, &exs, dp);
                    let res: Vec<(Hit, Option<Hmm>)> = if util::workers() <= 1 || blk.len() < 8 {
                        outs.into_iter()
                            .enumerate()
                            .map(|(k, vo)| {
                                let id = blk[k];
                                let t = &kept[&id];
                                (viterbi::hit_from_vitout(par, q, t, id, &self.entries[id].name, vo), None)
                            })
                            .collect()
                    } else {
                        let entries = &self.entries;
                        let blk_ref = &blk;
                        let kept_ref = &kept;
                        let chunk = outs.len().div_ceil(util::workers()).max(8);
                        let chunks: Vec<Vec<(Hit, Option<Hmm>)>> = std::thread::scope(|sc| {
                            let hs: Vec<_> = outs
                                .chunks_mut(chunk)
                                .enumerate()
                                .map(|(ci, ch)| {
                                    let base = ci * chunk;
                                    sc.spawn(move || {
                                        ch.iter_mut()
                                            .enumerate()
                                            .map(|(j, vo)| {
                                                let id = blk_ref[base + j];
                                                let t = &kept_ref[&id];
                                                let vo = std::mem::take(vo);
                                                (viterbi::hit_from_vitout(par, q, t, id, &entries[id].name, vo), None)
                                            })
                                            .collect()
                                    })
                                })
                                .collect();
                            hs.into_iter().map(|h| h.join().expect("worker thread panicked")).collect()
                        });
                        chunks.into_iter().flatten().collect()
                    };
                    self.timing.add("viterbi alt passes (simd)", t0);
                    res
                };
                for (mut hit, t) in block_hits {
                    hit.irep = alignment + 1;
                    if hit.score > par.smin {
                        to_align.push(hit.entry);
                        excluded.entry(hit.entry).or_default().push(ExcludedPath {
                            i: hit.i.clone(),
                            j: hit.j.clone(),
                            nsteps: hit.nsteps,
                        });
                        if let Some(t) = t {
                            kept.insert(hit.entry, t);
                        }
                    }
                    ret.push(hit);
                }
                if early {
                    let sum = viterbi::calculate_early_stop(par, q, &ret, start);
                    let cutoff = (size as f64 * par.filter_thresh) as f32;
                    if sum < cutoff {
                        break;
                    }
                }
                start += block;
            }
            to_align.drain(0..all);
            kept.retain(|id, _| to_align.contains(id));
        }
        if let Some(pb) = pb_after {
            self.pb = pb;
        }
        ret
    }

    /// Parallel MAC realignment: groups hits by entry name (matching upstream order and `pb`
    /// propagation for `.hhm` entries), then realigns each group concurrently with a per-worker
    /// `PosteriorWorkspace`.
    fn realign_parallel(&mut self) {
        posterior::prepare_query(&mut self.q);
        let selected = posterior::select_for_realign(&self.par, self.q.l, &self.hitlist);
        let mut by_name: std::collections::BTreeMap<String, Vec<usize>> = std::collections::BTreeMap::new();
        for k in selected {
            by_name.entry(self.hitlist.hits[k].entry_name.clone()).or_default().push(k);
        }
        let mut groups: Vec<(Vec<usize>, [f32; 20])> = Vec::with_capacity(by_name.len());
        let mut pb = self.pb;
        for (_, mut g) in by_name {
            g.sort_by_key(|&k| self.hitlist.hits[k].irep);
            let pb_before = pb;
            let id = self.hitlist.hits[g[0]].entry;
            if self.entries[id].e.kind == DbKind::Hhm {
                hhm::read_hhm_null_pb(self.entry_data(id), &mut pb);
            }
            groups.push((g, pb_before));
        }
        let ng = groups.len();
        if ng > 0 {
            let par = &self.par;
            let q = &self.q;
            let m = &self.m;
            let entries = &self.entries;
            let dbs = &self.dbs;
            let nw = util::workers().min(ng).max(1);
            let group_slots: Vec<std::sync::Mutex<Vec<Hit>>> = groups
                .iter()
                .map(|(g, _)| {
                    std::sync::Mutex::new(g.iter().map(|&k| std::mem::take(&mut self.hitlist.hits[k])).collect())
                })
                .collect();
            let mut order: Vec<usize> = (0..ng).collect();
            order.sort_unstable_by(|&a, &b| {
                let la = self.hitlist.hits[groups[a].0[0]].l;
                let lb = self.hitlist.hits[groups[b].0[0]].l;
                lb.cmp(&la).then_with(|| a.cmp(&b))
            });
            let order_ref = &order;
            let next = std::sync::atomic::AtomicUsize::new(0);
            let work = || {
                let mut ws = posterior::PosteriorWorkspace::default();
                loop {
                    let oi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if oi >= ng {
                        break;
                    }
                    let gi = order_ref[oi];
                    let mut hits = std::mem::take(&mut *group_slots[gi].lock().unwrap());
                    let mut g_pb = groups[gi].1;
                    let id = hits[0].entry;
                    let ent = &entries[id];
                    let data = dbs[ent.db].entry_data(&ent.e);
                    let (mut t, fmt) = hhm::template_from_entry(par, data, &ent.name, par.wg, &mut g_pb, m);
                    pseudo::prepare_template_hmm(par, q, &mut t, fmt, true, m, &g_pb);
                    let mut excluded: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
                    for hit in &mut hits {
                        posterior::realign(par, q, &mut t, hit, &excluded, &mut ws);
                        excluded.push((hit.alt_i.clone(), hit.alt_j.clone()));
                    }
                    *group_slots[gi].lock().unwrap() = hits;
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
            for ((g, _), slot) in groups.into_iter().zip(group_slots) {
                for (k, h) in g.into_iter().zip(slot.into_inner().unwrap()) {
                    self.hitlist.hits[k] = h;
                }
            }
        }
        self.pb = pb;
        posterior::delete_short_alignments(&self.par, &mut self.hitlist, MINCOLS_REALIGN);
    }

    /// `HHblits::add_hits_to_hitlist`
    fn add_hits_to_hitlist(&mut self, hits: Vec<Hit>) {
        let par = &self.par;
        self.hitlist.push_all(hits);
        self.hitlist.sort_list();
        self.hitlist.calculate_pvalues(&self.q, par.loc, par.ssm, par.ssw);
        if par.prefilter {
            self.hitlist.calculate_hhblits_evalues(&self.q, par.dbsize, par.alphaa, par.alphab, par.alphac, par.prefilter_evalue_thresh);
        }
    }

    /// `HHDatabaseEntry::getTemplateA3M`
    fn template_a3m(&self, id: usize) -> Alignment {
        let ent = &self.entries[id];
        let db = &self.dbs[ent.db];
        let a3m = db
            .a3m_database
            .as_ref()
            .unwrap_or_else(|| panic!("{}: merging hits needs the _a3m database", db.basename));
        let e = a3m
            .entry_by_name(&ent.name)
            .unwrap_or_else(|| panic!("{}: A3M {} not found", db.basename, ent.name));
        let data = a3m.data(e);
        let mut end = data.len();
        while end > 0 && data[end - 1] == 0 {
            end -= 1;
        }
        let mut tali = Alignment::read(&data[..end], &ent.name, &self.par);
        tali.compress(&ent.name, self.par.m_template);
        tali
    }

    /// `HHblits::mergeHitsToQuery` over `hits` (in list order).
    fn merge_hits_to_query(&mut self, hits: &[Hit], min_col_realign: i32) {
        let par = &self.par;
        const COV_ABS: f32 = 25.0;
        let cov_tot = ((((COV_ABS / self.qali.l as f32) * 100.0) as f64 + 0.5) as i32).min(70).max(par.coverage);
        for h in hits {
            if h.eval > 100.0 * par.e {
                break;
            }
            if h.eval > par.e || h.matched_cols < min_col_realign {
                continue;
            }
            let key = hit_key(h);
            if self.previous_hits.contains(&key) || self.premerged_hits.contains(&key) {
                continue;
            }
            let mut tali = self.template_a3m(h.entry);
            let path: Vec<(i32, i32)> = (1..=h.nsteps as usize).rev().map(|s| (h.i[s], h.j[s])).collect();
            let mh = MergeHit { i1: h.i1, i2: h.i2, j1: h.j1, j2: h.j2, path: &path };
            if let Some(all) = self.qali_allseqs.as_mut() {
                // merged before Tali is filtered
                all.merge_master_slave(&mh, &tali);
            }
            tali.n_filtered = tali.filter(par.max_seqid_db, &self.m.s, par.coverage_db, par.qid_db, par.qsc_db, par.ndiff_db);
            if par.interim_filter_full && tali.n_filtered as usize + self.qali.n_in >= par.maxseq as usize {
                self.qali.n_filtered = self.qali.filter(par.max_seqid, &self.m.s, cov_tot, par.qid, par.qsc, par.ndiff);
                self.qali.shrink();
            }
            self.qali.merge_master_slave(&mh, &tali);
            if self.qali.n_in >= par.maxseq as usize {
                break;
            }
        }
        self.qali.compress("merged A3M file", 1);
        self.qali.filter_for_display(par.max_seqid, par.mark, &self.m.s, par.coverage, par.qid, par.qsc, par.nseqdis);
        self.qali.n_filtered = self.qali.filter(par.max_seqid, &self.m.s, cov_tot, par.qid, par.qsc, par.ndiff);
    }

    /// `Qali->FrequenciesAndTransitions(q, ...)` + `NeutralizeTags`.
    fn rebuild_query(&mut self) {
        let par = &self.par;
        let mut q = Hmm::with_len(0);
        self.qali.frequencies_and_transitions(&mut q, par.wg, par, MAXSEQDIS, &self.pb, &self.m.sim);
        if par.notags {
            pseudo::neutralize_tags(&mut q, &self.pb);
        }
        self.q = q;
    }

    /// One query round of `HHblits::run` (see upstream for the control flow).
    pub fn run(&mut self, infile: &str) {
        let t_all = Instant::now();
        let t0 = Instant::now();
        let mut pb = self.pb;
        let (q, qali) = hhm::read_query(&self.par, infile, MAXSEQDIS, &mut pb, &self.m);
        self.pb = pb;
        self.q = q;
        self.qali = qali;
        self.qali_allseqs = self.par.allseqs.then(|| {
            let mut all = self.qali.clone();
            let n = all.n_in;
            all.keep[..n].fill(1);
            all
        });
        if self.par.notags {
            let pb = self.pb;
            pseudo::neutralize_tags(&mut self.q, &pb);
        }
        self.timing.add("read query", t0);

        let mut search_counter: BTreeSet<String> = BTreeSet::new();
        let mut new_ids: Vec<usize> = Vec::new();
        let mut old_ids: Vec<usize> = Vec::new();
        if !self.par.prefilter {
            for d in 0..self.dbs.len() {
                let es = self.dbs[d].init_no_prefilter();
                new_ids.extend(self.register(d, es));
            }
            for &id in &new_ids {
                search_counter.insert(self.entries[id].name.clone());
            }
        }

        for round in 1..=self.par.num_rounds {
            if self.par.premerge > 0 && round > 1 && self.previous_hits.len() as i32 >= self.par.premerge {
                self.par.premerge = 0;
            } else {
                self.par.premerge -= self.previous_hits.len() as i32;
            }
            self.q_tmp = self.q.clone();
            let t0 = Instant::now();
            let pb = self.pb;
            let pref_qp = if self.par.prefilter {
                let qp = pseudo::prepare_query_and_prefilter_hmm(
                    &self.par,
                    &mut self.q,
                    &self.q_tmp,
                    self.engine_hhm,
                    self.engine_prefilter,
                    &self.m,
                    &pb,
                );
                Some(qp)
            } else {
                pseudo::prepare_query_hmm(&self.par, pseudo::FORMAT_HHM, &mut self.q, self.engine_hhm, &self.m, &pb);
                None
            };
            self.timing.add("prepare query (CRF pseudocounts)", t0);
            let q_rescore = self.q.clone();

            if self.par.prefilter {
                let t0 = Instant::now();
                new_ids.clear();
                old_ids.clear();
                self.q_tmp = pref_qp.unwrap();
                for d in 0..self.dbs.len() {
                    let prev = &self.previous_hits;
                    let is_prev = |k: &str| prev.contains(k);
                    let (n, o, _) = self.dbs[d].prefilter_db(&self.prefilters[d], &self.q_tmp, &is_prev, &self.par);
                    let n = self.register(d, n);
                    let o = self.register(d, o);
                    new_ids.extend(n);
                    old_ids.extend(o);
                }
                for &id in &new_ids {
                    search_counter.insert(self.entries[id].name.clone());
                }
                self.timing.add("prefilter", t0);
            }
            self.hitlist.n_searched = search_counter.len() as i32;
            if new_ids.is_empty() {
                break;
            }

            let hits = self.viterbi_runner(&q_rescore, &new_ids);
            self.add_hits_to_hitlist(hits);

            let mut new_hits = 0;
            for h in &self.hitlist.hits {
                if h.eval > 100.0 * self.par.e {
                    break;
                }
                if h.eval > self.par.e {
                    continue;
                }
                new_hits += 1;
            }

            if new_hits == 0 || round == self.par.num_rounds {
                if !old_ids.is_empty() && self.par.realign_old_hits {
                    let hits = self.viterbi_runner(&q_rescore, &old_ids);
                    self.add_hits_to_hitlist(hits);
                    new_ids.extend(old_ids.iter().copied());
                } else if !self.par.realign_old_hits && !self.previous_hits.is_empty() {
                    self.rescore_with_viterbi_keep_alignment(&q_rescore);
                }
            }
            if self.par.premerge > 0 {
                let t0 = Instant::now();
                self.premerge_inline();
                self.timing.add("premerge", t0);
            }
            if self.par.realign {
                let t0 = Instant::now();
                self.realign_parallel();
                self.timing.add("MAC realign", t0);
            }
            let need_ali = round < self.par.num_rounds
                || !self.par.alnfile.is_empty()
                || !self.par.psifile.is_empty()
                || !self.par.hhmfile.is_empty();
            if need_ali {
                let t0 = Instant::now();
                if new_hits > 0 {
                    let hits = std::mem::take(&mut self.hitlist.hits);
                    self.merge_hits_to_query(&hits, MINCOLS_REALIGN);
                    self.hitlist.hits = hits;
                }
                self.timing.add("end-of-round: merge + filter", t0);
                let t0 = Instant::now();
                self.rebuild_query();
                self.timing.add("end-of-round: rebuild query", t0);
            }
            if new_hits == 0
                || round == self.par.num_rounds
                || self.q.neff_hmm > self.par.neffmax
                || self.qali.n_in >= self.par.maxseq as usize
            {
                break;
            }
            // keep good hits for the next round
            let hits = std::mem::take(&mut self.hitlist.hits);
            for h in hits {
                let key = hit_key(&h);
                if !self.par.already_seen_filter || h.eval > self.par.e || self.previous_hits.contains(&key) {
                    continue;
                }
                self.previous_hits.add(key, h);
            }
        }
        self.timing.add("total search", t_all);
        let _ = &self.alis;
    }

    /// `HHblits::premerge` with the merge step (`mergeHitsToQuery` of the single realigned hit
    /// + query rebuild with prefilter pseudocounts) between realignments.
    fn premerge_inline(&mut self) {
        let par = self.par.clone();
        let lmax_mem = posterior::lmaxmem(&par, self.q.l);
        let bz = par.big_b.max(par.big_z);
        let small_bz = par.b.max(par.z);
        let mut ws = posterior::PosteriorWorkspace::default();
        let mut premerged = 0;
        let mut k = 0;
        while k < self.hitlist.hits.len() && premerged < par.premerge {
            let h = &self.hitlist.hits[k];
            k += 1;
            if h.l as i64 > lmax_mem {
                continue;
            }
            if premerged >= bz {
                break;
            }
            if premerged >= small_bz && h.probab < par.p {
                break;
            }
            if premerged >= small_bz && h.eval > par.big_e {
                continue;
            }
            premerged += 1;
            if h.eval > par.e {
                continue;
            }
            let t0 = Instant::now();
            let mut q = std::mem::replace(&mut self.q, Hmm::with_len(0));
            let mut list = std::mem::replace(&mut self.hitlist, HitList::new());
            {
                let mut provider = PbTemplates { s: self };
                posterior::execute_computation(&par, &mut q, &mut list, &[k - 1], &mut provider, &mut ws);
            }
            self.q = q;
            self.hitlist = list;
            self.timing.add("  premerge: realign 1 hit", t0);
            let t0 = Instant::now();
            let hit = self.hitlist.hits[k - 1].clone();
            self.merge_hits_to_query(std::slice::from_ref(&hit), MINCOLS_REALIGN);
            self.premerged_hits.add(hit_key(&hit), ());
            self.timing.add("  premerge: merge + filter", t0);
            let t0 = Instant::now();
            self.rebuild_query();
            self.timing.add("  premerge: frequencies", t0);
            let t0 = Instant::now();
            let pb = self.pb;
            let q = &mut self.q;
            if par.nocontxt {
                pseudo::prepare_pseudocounts(q, &self.m.r);
                pseudo::add_amino_acid_pseudocounts(
                    q,
                    par.pc_prefilter_nocontext_mode,
                    par.pc_prefilter_nocontext_a,
                    par.pc_prefilter_nocontext_b,
                    par.pc_prefilter_nocontext_c,
                );
            } else {
                pseudo::add_context_specific_pseudocounts(q, self.engine_prefilter.unwrap(), &par.pc_prefilter_context_engine);
            }
            pseudo::calculate_amino_acid_background(q, &pb);
            pseudo::add_transition_pseudocounts(q, &par);
            pseudo::log2_lin_transition_probs(q, 1.0);
            self.timing.add("  premerge: pseudocounts", t0);
        }
    }

    /// `HHblits::RescoreWithViterbiKeepAlignment`
    fn rescore_with_viterbi_keep_alignment(&mut self, q_rescore: &Hmm) {
        let ids: Vec<usize> = self.previous_hits.iter().filter(|(_, h)| h.irep == 1).map(|(_, h)| h.entry).collect();
        let hits = self.viterbi_runner(q_rescore, &ids);
        for h in hits {
            let key = hit_key(&h);
            if let Some(mut cur) = self.previous_hits.remove(&key) {
                self.previous_hits.add(key, h.clone());
                cur.score = h.score;
                cur.score_aass = h.score_aass;
                cur.score_ss = h.score_ss;
                cur.pval = h.pval;
                cur.log_pval = h.log_pval;
                cur.eval = h.eval;
                cur.log_eval = h.log_eval;
                cur.probab = h.probab;
                self.hitlist.hits.push(cur);
            }
        }
        let par = &self.par;
        self.hitlist.sort_list();
        self.hitlist.calculate_pvalues(&self.q, par.loc, par.ssm, par.ssw);
        if par.prefilter {
            self.hitlist.calculate_hhblits_evalues(&self.q, par.dbsize, par.alphaa, par.alphab, par.alphac, par.prefilter_evalue_thresh);
        }
    }

    // ---- output -------------------------------------------------------------------------

    fn hhr_query(q: &Hmm) -> HhrQuery {
        HhrQuery {
            name: q.name.clone(),
            longname: q.longname.clone(),
            file: q.file.clone(),
            fam: q.fam.clone(),
            sfam: q.sfam.clone(),
            fold: q.fold.clone(),
            cl: q.cl.clone(),
            l: q.l as i32,
            n_in: q.n_in,
            n_filtered: q.n_filtered,
            neff_hmm: q.neff_hmm,
            seqs: DisplaySeqs {
                sname: q.sname.clone(),
                seq: q.seq.clone(),
                n_display: q.n_display,
                nfirst: q.nfirst,
                nss_dssp: q.nss_dssp,
                nsa_dssp: q.nsa_dssp,
                nss_pred: q.nss_pred,
                nss_conf: q.nss_conf,
                ncons: q.ncons,
            },
        }
    }

    fn take_hhr_hits(&mut self) -> Vec<HhrHit> {
        std::mem::take(&mut self.hitlist.hits)
            .into_iter()
            .map(|h| HhrHit {
                name: h.name,
                longname: h.longname,
                file: h.file,
                fam: h.fam,
                sfam: h.sfam,
                fold: h.fold,
                cl: h.cl,
                l: h.l,
                score: h.score,
                score_ss: h.score_ss,
                score_aass: h.score_aass,
                pval: h.pval,
                log_pval: h.log_pval,
                eval: h.eval,
                log_eval: h.log_eval,
                probab: h.probab,
                i1: h.i1,
                i2: h.i2,
                j1: h.j1,
                j2: h.j2,
                matched_cols: h.matched_cols,
                sum_of_probs: h.sum_of_probs,
                neff_hmm: h.neff_hmm,
                nsteps: h.nsteps,
                i: h.i,
                j: h.j,
                states: h.states,
                s: h.s,
                p_posterior: h.p_posterior,
                seqs: DisplaySeqs {
                    sname: h.sname,
                    seq: h.seq,
                    n_display: h.n_display,
                    nfirst: h.nfirst,
                    nss_dssp: h.nss_dssp,
                    nsa_dssp: h.nsa_dssp,
                    nss_pred: h.nss_pred,
                    nss_conf: h.nss_conf,
                    ncons: h.ncons,
                },
            })
            .collect()
    }

    /// The app's output stage (`printHitList` + `write*File`).
    pub fn write_outputs(&mut self) {
        let date = hhr::ctime_now();
        let hits = self.take_hhr_hits();
        let par = &self.par;
        if par.v >= 2 {
            let mut out = Vec::new();
            hhr::write_hit_list(&mut out, &Self::hhr_query(&self.q), &hits, par, self.hitlist.n_searched, &date);
            use std::io::Write;
            std::io::stdout().write_all(&out).expect("stdout");
        }
        if !par.outfile.is_empty() {
            let mut out = Vec::new();
            hhr::write_hhr(&mut out, &Self::hhr_query(&self.q_tmp), &hits, par, &self.m.s, self.hitlist.n_searched, &date);
            write_file(&par.outfile, &out);
        }
        if !par.scorefile.is_empty() {
            let mut out = Vec::new();
            hhr::write_scores(&mut out, &Self::hhr_query(&self.q), &hits);
            write_file(&par.scorefile, &out);
        }
        if !par.m8file.is_empty() {
            let mut out = Vec::new();
            hhr::write_blasttab(&mut out, &Self::hhr_query(&self.q), &hits, par.nseqdis, par.p, par.b, par.big_e);
            write_file(&par.m8file, &out);
        }
        if !par.hhmfile.is_empty() {
            let pb = self.pb;
            pseudo::add_amino_acid_pseudocounts(&mut self.q, 0, 0.0, 0.0, 1.0);
            pseudo::calculate_amino_acid_background(&mut self.q, &pb);
            let out = hhm::write_hhm(&self.q, &self.par, &self.par.argv, &pb, &date);
            write_file(&self.par.hhmfile, &out);
        }
        if !self.par.alnfile.is_empty() {
            write_file(&self.par.alnfile, &self.qali_allseqs.as_ref().unwrap_or(&self.qali).write_a3m());
        }
        if !self.par.psifile.is_empty() || !self.par.alitabfile.is_empty() || !self.par.pairwisealisfile.is_empty() {
            panic!("-opsi / -atab / -Ofas,-Oa2m,-Oa3m outputs are not supported");
        }
        if timing_enabled(self.par.v) {
            for (n, s) in &self.timing.stages {
                eprintln!("[timing] {n:<36} {:>9.3} ms", s * 1e3);
            }
            if let Some(Ok(c)) = (gpu::loaded() == Some(true)).then(gpu::cuda) {
                eprintln!("[timing] {:<36} {:>9.3} ms", "cuda load + init (background)", gpu::load_seconds() * 1e3);
                eprintln!("[timing] cuda device {} peak VRAM {:.1} MB", c.device, c.peak_bytes() as f64 / 1048576.0);
            }
        }
    }
}

/// Template provider for MAC realignment that reads through the run's shared `pb`.
struct PbTemplates<'s, 'a> {
    s: &'s mut Search<'a>,
}

impl RealignTemplates for PbTemplates<'_, '_> {
    fn template(&mut self, hit: &Hit, q: &Hmm) -> Hmm {
        let s = &mut *self.s;
        let id = hit.entry;
        let mut pb = s.pb;
        let (mut t, fmt) = hhm::template_from_entry(&s.par, s.entry_data(id), &s.entries[id].name, s.par.wg, &mut pb, &s.m);
        pseudo::prepare_template_hmm(&s.par, q, &mut t, fmt, true, &s.m, &pb);
        s.pb = pb;
        t
    }
}

fn timing_enabled(v: i32) -> bool {
    v >= 3 || std::env::var("HHSUITE_FAST_TIMING").is_ok_and(|x| x == "1")
}

fn write_file(path: &str, data: &[u8]) {
    if path == "stdout" {
        use std::io::Write;
        std::io::stdout().write_all(data).expect("stdout");
    } else {
        std::fs::write(path, data).unwrap_or_else(|e| panic!("cannot write {path}: {e}"));
    }
}

fn print_info() {
    println!("hhsuite-fast {} (HH-suite 3.3.0 hhsearch/hhblits drop-in)", env!("CARGO_PKG_VERSION"));
    let simd = if is_x86_feature_detected!("avx512f") {
        "AVX-512F (16 lanes)"
    } else if is_x86_feature_detected!("avx2") {
        "AVX2 (8 lanes)"
    } else {
        "scalar (fallback)"
    };
    println!("cpu: {} logical cores, Viterbi SIMD {simd}", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    match gpu::select("auto") {
        Ok(Some(c)) => println!(
            "cuda: {} via {} (runtime {}, driver {}, {} device(s))",
            c.device, c.library, c.runtime, c.driver, c.ndevices
        ),
        Ok(None) => println!("cuda: not available (CPU path)"),
        Err(e) => println!("cuda: error: {e}"),
    }
}

fn print_help(mode: Mode) {
    let (prog, what) = match mode {
        Mode::HHblits => ("hhblits", "iterative HMM-HMM search with prefilter"),
        _ => ("hhsearch", "HMM-HMM search of a query against a database"),
    };
    println!(
        "{prog} (hhsuite-fast {}, drop-in for HH-suite 3.3.0 {prog}): {what}\n\
         Usage: {prog} -i query[.a3m|.hhm|.fas] -d <db_base> [-d <db_base> ...] [options]\n\
         Takes the HH-suite 3.3.0 {prog} options; the common ones:\n\
         \x20 -i <file>     query alignment (A3M/A2M/FASTA) or HMM (.hhm)\n\
         \x20 -d <base>     database basename (<base>_hhm/_a3m/_cs219 .ffdata/.ffindex)\n\
         \x20 -o <file>     results (.hhr)          -oa3m <file>  merged query+hits A3M\n\
         \x20 -n <int>      search iterations (hhblits, default 2)\n\
         \x20 -e <float>    E-value cutoff for inclusion in the result alignment\n\
         \x20 -Z/-B/-z/-b   max/min hits in summary / alignments\n\
         \x20 -maxres <int> max HMM columns          -norealign   skip MAC realignment\n\
         \x20 -cpu <int>    threads (default 2)\n\
         \x20 --device cpu|cuda|auto   engine for the first Viterbi pass (default cpu)\n\
         \x20 --info        print CPU SIMD level and CUDA backend\n\
         See the HH-suite user guide for the full option list.",
        env!("CARGO_PKG_VERSION")
    );
}

/// CLI entry point: mode from argv[0] (`hhsearch`, `hhblits`) or the first argument.
pub fn cli_main() -> i32 {
    let t_start = Instant::now();
    let argv: Vec<String> = std::env::args().collect();
    let prog = argv.first().map(|a| a.rsplit('/').next().unwrap_or(a).to_string()).unwrap_or_default();
    let (mode, args): (Option<Mode>, Vec<String>) = if prog.contains("hhblits") {
        (Some(Mode::HHblits), argv.clone())
    } else if prog.contains("hhsearch") {
        (Some(Mode::HHsearch), argv.clone())
    } else {
        match argv.get(1).map(|s| s.as_str()) {
            Some("hhblits") => (Some(Mode::HHblits), argv[1..].to_vec()),
            Some("hhsearch") => (Some(Mode::HHsearch), argv[1..].to_vec()),
            Some("--info") | Some("info") => (None, vec![]),
            Some("--version") | Some("-V") => {
                println!("hhsuite-fast {} (HH-suite 3.3.0 hhsearch/hhblits drop-in)", env!("CARGO_PKG_VERSION"));
                return 0;
            }
            _ => {
                eprintln!("usage: {prog} hhsearch|hhblits <upstream options>   |   {prog} --info   |   {prog} --version");
                return 1;
            }
        }
    };
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("hhsuite-fast {} (HH-suite 3.3.0 hhsearch/hhblits drop-in)", env!("CARGO_PKG_VERSION"));
        return 0;
    }
    if args.iter().any(|a| a == "--info") || mode.is_none() {
        print_info();
        return 0;
    }
    let mode = mode.unwrap();
    let par = match cli::parse(mode, &args) {
        Ok(p) => p,
        Err(CliError::Help) => {
            print_help(mode);
            return 0;
        }
        Err(CliError::Usage(m)) => {
            eprintln!("ERROR: {m}");
            return 1;
        }
    };
    util::set_workers(par.threads.max(1) as usize);
    let infile = par.infile.clone();
    let mut s = Search::new(par);
    s.run(&infile);
    s.write_outputs();
    if timing_enabled(s.par.v) {
        eprintln!("[timing] {:<36} {:>9.3} ms", "process start -> outputs written", t_start.elapsed().as_secs_f64() * 1e3);
    }
    0
}
