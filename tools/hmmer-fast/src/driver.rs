//! hmmsearch and hmmscan drivers: stream models and sequences in memory-bounded blocks
//! through the comparison engine, and write HMMER 3.4 output in C's order.
//!
//! hmmsearch: query models are taken in groups (bounded by a model-memory budget); the
//! target database is streamed once per group (cached in memory when small enough), with a
//! read-ahead thread parsing the next batch while the engine runs.
//!
//! hmmscan is the transpose: query sequences are taken in large chunks and the model database
//! (binary pack from `hmmpress` if present, else ASCII) is streamed once per chunk. Z defaults
//! to the number of models, exactly as in C.

use crate::engine::Engine;
use crate::gpupipe;
use crate::hmm::Hmm;
use crate::model::ModelCtx;
use crate::output::{self, DisplayOpts, OptEcho, Stopwatch, Timing};
use crate::pack::ModelSource;
use crate::pipeline::{Mode, PliConfig};
use crate::seqio::{FastaReader, SeqBatch};
use crate::simd::Isa;
use crate::tophits::TopHits;
use crate::types::PipelineStats;
use std::io::Write;
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::time::Instant;

pub struct RunOpts {
    pub opts: OptEcho,
    pub pli: PliConfig,
    pub hmmfile: String,
    pub seqfile: String,
    /// main output (stdout or -o file)
    pub out: Box<dyn Write + Send>,
    pub tbl: Option<Box<dyn Write + Send>>,
    pub dom: Option<Box<dyn Write + Send>>,
    /// resident budget for built models of one group, bytes
    pub model_budget: usize,
    /// residues per sequence batch
    pub batch_res: usize,
    /// cache the whole target DB in memory across model groups if it has at most this many residues
    pub db_cache_res: usize,
    /// approximate bytes of hits (with alignments) one hmmsearch model group may hold
    pub hit_budget: usize,
}

/// Approximate heap bytes held by a hit (strings dominate: alignment display lines).
fn hit_bytes(h: &crate::types::Hit) -> usize {
    let s = |x: &Option<String>| x.as_ref().map_or(0, |v| v.len() + 24);
    let mut b = 256 + h.name.len() + s(&h.acc) + s(&h.desc);
    for d in &h.dcl {
        b += 160;
        if let Some(a) = &d.ad {
            b += 400 + a.model.len() + a.mline.len() + a.aseq.len() + s(&a.ppline) + s(&a.rfline) + s(&a.mmline) + s(&a.csline);
            b += a.hmmname.len() + a.hmmacc.len() + a.sqname.len() + a.sqacc.len();
        }
    }
    b
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("\nError: {msg}");
    std::process::exit(1);
}

fn io<T>(r: std::io::Result<T>) -> T {
    r.unwrap_or_else(|e| die(format!("write failed: {e}")))
}

/// Build ModelCtx for a block of HMMs in parallel (profile configuration is per-model work).
fn build_models(hmms: &[Hmm], first_idx: usize, isa: Isa, threads: usize) -> Vec<ModelCtx> {
    let n = hmms.len();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<ModelCtx>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads.min(n).max(1) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                *slots[i].lock().unwrap() = Some(ModelCtx::new(first_idx + i, &hmms[i], isa));
            });
        }
    });
    slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect()
}

/// Pull the next group of HMMs whose built size fits `budget` (at least one model).
fn next_group(src: &mut ModelSource, pending: &mut Option<Hmm>, budget: usize, max_models: usize) -> Vec<Hmm> {
    let mut g = Vec::new();
    let mut bytes = 0usize;
    loop {
        let h = match pending.take() {
            Some(h) => h,
            None => match src.next() {
                Ok(Some(h)) => h,
                Ok(None) => break,
                Err(e) => die(e),
            },
        };
        let b = ModelCtx::approx_bytes(h.m);
        if !g.is_empty() && (bytes + b > budget || g.len() >= max_models) {
            *pending = Some(h);
            break;
        }
        bytes += b;
        g.push(h);
    }
    g
}

/// Target sequence database, streamed with a read-ahead thread, optionally cached.
struct SeqDb {
    path: String,
    batch_res: usize,
    cache_cap: usize,
    cache: Option<Vec<Arc<SeqBatch>>>,
}

impl SeqDb {
    /// Calls `f` on every batch in file order.
    fn for_each(&mut self, mut f: impl FnMut(Arc<SeqBatch>)) {
        if let Some(c) = &self.cache {
            for b in c {
                f(b.clone());
            }
            return;
        }
        let path = self.path.clone();
        let batch_res = self.batch_res;
        let (tx, rx) = sync_channel::<SeqBatch>(1);
        let mut cache: Option<Vec<Arc<SeqBatch>>> = Some(Vec::new());
        let mut cached_res = 0usize;
        std::thread::scope(|sc| {
            sc.spawn(move || {
                let mut rdr = FastaReader::open(&path).unwrap_or_else(|e| die(format!("Failed to open sequence file {path} for reading: {}", e.0)));
                loop {
                    let mut b = SeqBatch::default();
                    match rdr.read_batch(&mut b, batch_res, usize::MAX) {
                        Ok(true) => {
                            if tx.send(b).is_err() {
                                break;
                            }
                        }
                        Ok(false) => break,
                        Err(e) => die(format!("Parse failed (sequence file {path}):\n{}", e.0)),
                    }
                }
            });
            for b in rx {
                let b = Arc::new(b);
                f(b.clone());
                if let Some(c) = cache.as_mut() {
                    cached_res += b.residues();
                    if cached_res <= self.cache_cap {
                        c.push(b);
                    } else {
                        cache = None;
                    }
                }
            }
        });
        self.cache = cache;
    }
}

fn group_timing(t: Timing, n: usize) -> Timing {
    let n = n.max(1) as f64;
    Timing { user: t.user / n, sys: t.sys / n, elapsed: t.elapsed / n }
}

pub fn hmmsearch(eng: &Engine, mut ro: RunOpts) {
    let disp: DisplayOpts = ro.opts.display();
    io(output::write_header(&mut *ro.out, Mode::Search, &ro.opts, &ro.hmmfile, &ro.seqfile));
    let mut src = ModelSource::open(&ro.hmmfile, true).unwrap_or_else(|e| die(e));
    let mut db = SeqDb { path: ro.seqfile.clone(), batch_res: ro.batch_res, cache_cap: ro.db_cache_res, cache: None };
    let mut pending = None;
    let mut nquery = 0usize;
    let mut model_idx = 0usize;
    // Group size adapts to the hit volume seen so far, so held hits stay within hit_budget.
    let mut group_cap = 16usize;
    loop {
        let hmms = next_group(&mut src, &mut pending, ro.model_budget, group_cap);
        if hmms.is_empty() {
            break;
        }
        let sw = Stopwatch::start();
        let g_n = hmms.len();
        let tb = crate::prof::start();
        let models = build_models(&hmms, model_idx, eng.isa, eng.threads);
        crate::prof::add(crate::prof::BUILD, tb, g_n as u64);
        model_idx += g_n;
        let cfgs: Vec<PliConfig> = hmms
            .iter()
            .map(|h| {
                let mut c = ro.pli.clone();
                c.new_model_thresholds(&h.cutoff, &h.name).unwrap_or_else(|e| die(e.trim_end()));
                c
            })
            .collect();
        let mut ths: Vec<TopHits> = (0..g_n).map(|_| TopHits::new()).collect();
        let mut stats: Vec<PipelineStats> = hmms
            .iter()
            .map(|h| PipelineStats { nmodels: 1, nnodes: h.m as u64, ..Default::default() })
            .collect();
        let (mut nseqs, mut nres) = (0u64, 0u64);
        let mut held = 0usize;
        let mut absorb = |r: crate::engine::PairResults| {
            for (g, _s, h) in r.hits {
                held += hit_bytes(&h);
                ths[g].push(h);
            }
            for (st, pm) in stats.iter_mut().zip(&r.per_model) {
                st.merge(pm);
            }
        };
        if let Some(gpu) = eng.gpu.as_ref() {
            // GPU cascade of batch k+1 runs on a helper thread while the CPU threads do the
            // post stage (domain definition, alignments) of batch k.
            let grp = gpupipe::upload_group(gpu, &models);
            let mut prev: Option<(Arc<SeqBatch>, gpupipe::CascadeOut)> = None;
            db.for_each(|batch| {
                nseqs += batch.n() as u64;
                nres += batch.residues() as u64;
                std::thread::scope(|sc| {
                    let (models, cfgs, grp, b) = (&models, &cfgs, &grp, batch.clone());
                    let job = sc.spawn(move || {
                        let t = Instant::now();
                        let co = gpupipe::cascade(gpu, grp, eng.isa, eng.threads, models, cfgs, &b);
                        (co, t.elapsed().as_secs_f64())
                    });
                    let tp = Instant::now();
                    if let Some((pb, co)) = prev.take() {
                        absorb(eng.post(models, cfgs, &pb, pb.first_index, &co));
                    }
                    let t_post = tp.elapsed().as_secs_f64();
                    let tw = crate::prof::start();
                    let (co, t_casc) = job.join().unwrap_or_else(|_| die("GPU worker thread panicked"));
                    crate::prof::add(crate::prof::GPU_WAIT, tw, 1);
                    gpupipe::balance(t_casc, t_post);
                    if crate::prof::enabled() {
                        let mx = crate::engine::ITEM_MAX.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
                        let sm = crate::engine::ITEM_SUM.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
                        eprintln!("# batch: cascade {t_casc:.3} s, post {t_post:.3} s (items {sm:.2} thread-s, longest {mx:.3} s)");
                    }
                    prev = Some((batch, co));
                });
            });
            if let Some((pb, co)) = prev.take() {
                absorb(eng.post(&models, &cfgs, &pb, pb.first_index, &co));
            }
        } else {
            db.for_each(|batch| {
                nseqs += batch.n() as u64;
                nres += batch.residues() as u64;
                absorb(eng.run(&models, &cfgs, &batch, batch.first_index));
            });
        }
        drop(models);
        let per_model = held / g_n + 1;
        if crate::prof::enabled() {
            let st = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let kb = |k: &str| st.lines().find(|l| l.starts_with(k)).map(|l| l.split_whitespace().nth(1).unwrap_or("0").to_string()).unwrap_or_default();
            eprintln!("# group: {g_n} models, held hits {:.1} MB (estimate), VmRSS {} kB, VmHWM {} kB", held as f64 / 1048576.0, kb("VmRSS"), kb("VmHWM"));
        }
        // at most double per group (a first group with few hits must not license one huge group),
        // at most 32 models (one group of hit-heavy models sets the peak RSS)
        group_cap = (ro.hit_budget / (2 * per_model)).clamp(4, 32).min(group_cap * 2);
        let timing = group_timing(sw.stop(), g_n);
        let to = crate::prof::start();
        for (g, h) in hmms.iter().enumerate() {
            nquery += 1;
            let st = &mut stats[g];
            st.nseqs = nseqs;
            st.nres = nres;
            let mut pli = cfgs[g].clone();
            let th = &mut ths[g];
            io(output::write_query_header(&mut *ro.out, Mode::Search, &h.name, h.acc.as_deref(), h.desc.as_deref(), h.m as i64));
            th.sort_by_sortkey();
            th.threshold(&mut pli, st);
            io(output::write_query_results(&mut *ro.out, th, &pli, st, &disp, Some(&timing)));
            if let Some(w) = ro.tbl.as_mut() {
                io(output::write_tabular_targets(&mut **w, &h.name, h.acc.as_deref(), th, &pli, nquery == 1));
            }
            if let Some(w) = ro.dom.as_mut() {
                io(output::write_tabular_domains(&mut **w, &h.name, h.acc.as_deref(), th, &pli, nquery == 1));
            }
            *th = TopHits::new();
        }
        crate::prof::add(crate::prof::OUTPUT, to, g_n as u64);
    }
    if nquery == 0 {
        die(format!("Failed to read any HMMs from {}", ro.hmmfile));
    }
    finish(&mut ro, Mode::Search);
}

pub fn hmmscan(eng: &Engine, mut ro: RunOpts) {
    let disp: DisplayOpts = ro.opts.display();
    io(output::write_header(&mut *ro.out, Mode::Scan, &ro.opts, &ro.hmmfile, &ro.seqfile));
    let mut qrdr = FastaReader::open(&ro.seqfile)
        .unwrap_or_else(|e| die(format!("Failed to open sequence file {} for reading: {}", ro.seqfile, e.0)));
    let mut nquery = 0usize;
    // Query chunks are large so the model database is streamed as few times as possible.
    const QUERY_CHUNK_RES: usize = 32 << 20;
    const QUERY_CHUNK_SEQS: usize = 200_000;
    loop {
        let mut q = SeqBatch::default();
        match qrdr.read_batch(&mut q, QUERY_CHUNK_RES, QUERY_CHUNK_SEQS) {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => die(format!("Parse failed (sequence file {}):\n{}", ro.seqfile, e.0)),
        }
        let sw = Stopwatch::start();
        let nq = q.n();
        let mut ths: Vec<TopHits> = (0..nq).map(|_| TopHits::new()).collect();
        let mut stats: Vec<PipelineStats> =
            (0..nq).map(|s| PipelineStats { nseqs: 1, nres: q.len[s] as u64, ..Default::default() }).collect();
        let mut src = ModelSource::open(&ro.hmmfile, true).unwrap_or_else(|e| die(e));
        let mut pending = None;
        let mut model_idx = 0usize;
        let (mut nmodels, mut nnodes) = (0u64, 0u64);
        let mut absorb = |r: crate::engine::PairResults, base: usize| {
            for (g, s, mut h) in r.hits {
                h.seqidx = (base + g) as i64;
                ths[s].push(h);
            }
            for (st, ps) in stats.iter_mut().zip(&r.per_seq) {
                st.n_past_msv += ps[0] as u64;
                st.n_past_bias += ps[1] as u64;
                st.n_past_vit += ps[2] as u64;
                st.n_past_fwd += ps[3] as u64;
            }
        };
        // GPU: the cascade of model group k+1 runs on a helper thread while the CPU threads do
        // the post stage of group k.
        let mut prev: Option<(Vec<ModelCtx>, Vec<PliConfig>, usize, gpupipe::CascadeOut)> = None;
        loop {
            let hmms = next_group(&mut src, &mut pending, ro.model_budget, 4096);
            if hmms.is_empty() {
                break;
            }
            let cfgs: Vec<PliConfig> = hmms
                .iter()
                .map(|h| {
                    let mut c = ro.pli.clone();
                    c.new_model_thresholds(&h.cutoff, &h.name).unwrap_or_else(|e| die(e.trim_end()));
                    c
                })
                .collect();
            let tb = crate::prof::start();
            let models = build_models(&hmms, model_idx, eng.isa, eng.threads);
            crate::prof::add(crate::prof::BUILD, tb, hmms.len() as u64);
            nmodels += hmms.len() as u64;
            nnodes += hmms.iter().map(|h| h.m as u64).sum::<u64>();
            drop(hmms);
            match eng.gpu.as_ref() {
                Some(gpu) => {
                    let co = std::thread::scope(|sc| {
                        let (m, c, qb) = (&models, &cfgs, &q);
                        let job = sc.spawn(move || {
                            let t = Instant::now();
                            let grp = gpupipe::upload_group(gpu, m);
                            let co = gpupipe::cascade(gpu, &grp, eng.isa, eng.threads, m, c, qb);
                            (co, t.elapsed().as_secs_f64())
                        });
                        let tp = Instant::now();
                        if let Some((pm, pc, base, pco)) = prev.take() {
                            absorb(eng.post(&pm, &pc, &q, q.first_index, &pco), base);
                        }
                        let t_post = tp.elapsed().as_secs_f64();
                        let tw = crate::prof::start();
                        let (co, t_casc) = job.join().unwrap_or_else(|_| die("GPU worker thread panicked"));
                        crate::prof::add(crate::prof::GPU_WAIT, tw, 1);
                        gpupipe::balance(t_casc, t_post);
                        co
                    });
                    prev = Some((models, cfgs, model_idx, co));
                }
                None => absorb(eng.run(&models, &cfgs, &q, q.first_index), model_idx),
            }
            model_idx = nmodels as usize;
        }
        if let Some((pm, pc, base, pco)) = prev.take() {
            absorb(eng.post(&pm, &pc, &q, q.first_index, &pco), base);
        }
        if nmodels == 0 {
            die(format!("Failed to read any HMMs from {}", ro.hmmfile));
        }
        let timing = group_timing(sw.stop(), nq);
        for s in 0..nq {
            nquery += 1;
            let st = &mut stats[s];
            st.nmodels = nmodels;
            st.nnodes = nnodes;
            let mut pli = ro.pli.clone();
            let th = &mut ths[s];
            let desc = if q.descs[s].is_empty() { None } else { Some(q.descs[s].as_str()) };
            io(output::write_query_header(&mut *ro.out, Mode::Scan, &q.names[s], None, desc, q.len[s] as i64));
            th.sort_by_sortkey();
            th.threshold(&mut pli, st);
            io(output::write_query_results(&mut *ro.out, th, &pli, st, &disp, Some(&timing)));
            if let Some(w) = ro.tbl.as_mut() {
                io(output::write_tabular_targets(&mut **w, &q.names[s], None, th, &pli, nquery == 1));
            }
            if let Some(w) = ro.dom.as_mut() {
                io(output::write_tabular_domains(&mut **w, &q.names[s], None, th, &pli, nquery == 1));
            }
            *th = TopHits::new();
        }
    }
    finish(&mut ro, Mode::Scan);
}

fn finish(ro: &mut RunOpts, mode: Mode) {
    if let Some(w) = ro.tbl.as_mut() {
        io(output::write_tabular_tail(&mut **w, mode, &ro.hmmfile, &ro.seqfile, &ro.opts));
        io(w.flush());
    }
    if let Some(w) = ro.dom.as_mut() {
        io(output::write_tabular_tail(&mut **w, mode, &ro.hmmfile, &ro.seqfile, &ro.opts));
        io(w.flush());
    }
    io(output::write_ok(&mut *ro.out));
    io(ro.out.flush());
}
