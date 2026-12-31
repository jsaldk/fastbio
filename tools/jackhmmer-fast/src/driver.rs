//! High-performance batched `phmmer` and `jackhmmer` drivers.
//!
//! - Parses and caches the target sequence database once in memory (up to `db_cache_res`, default
//!   400M residues -> holds all 575k Swiss-Prot sequences in ~280 MB RAM across all queries & rounds).
//! - Builds & calibrates query HMMs in parallel across worker threads.
//! - Runs all active queries together through our SIMD CPU or optional CUDA GPU engine.
//! - Produces 100% deterministic, byte-identical results across thread counts, SIMD ISAs, and GPUs.

use crate::bg::Bg;
use crate::calibrate::{calibrate_hmm_mt, CalibConfig};
use crate::engine::Engine;
use crate::gpupipe;
use crate::hmm::Hmm;
use crate::hmmbuild::{build_hmm_from_msa_mt, write_hmm_ascii, BuildConfig};
use crate::model::ModelCtx;
use crate::msa::{build_msa_from_hits, write_stockholm, Msa};
use crate::output::{self, DisplayOpts, OptEcho, Stopwatch, Timing};
use crate::pipeline::{Mode, PliConfig};
use crate::scoremat::{hmm_from_single_seq, ScoreMatrix};
use crate::seqio::{self, FastaReader, SeqBatch};
use crate::simd::Isa;
use crate::tophits::TopHits;
use crate::types::{PipelineStats, IS_DROPPED, IS_INCLUDED, IS_NEW};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct RunOpts {
    pub opts: OptEcho,
    pub pli: PliConfig,
    pub seqfile: String,
    pub seqdb: String,
    pub matrix: ScoreMatrix,
    pub popen: f32,
    pub pextend: f32,
    pub calib: CalibConfig,
    pub build: BuildConfig,
    pub max_iters: usize,
    pub out: Box<dyn Write + Send>,
    pub tbl: Option<Box<dyn Write + Send>>,
    pub dom: Option<Box<dyn Write + Send>>,
    pub pfam: Option<Box<dyn Write + Send>>,
    pub msa_out: Option<Box<dyn Write + Send>>,
    pub chkhmm: Option<String>,
    pub chkali: Option<String>,
    pub model_budget: usize,
    pub batch_res: usize,
    pub db_cache_res: usize,
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("\nError: {msg}");
    std::process::exit(1);
}

fn io<T>(r: std::io::Result<T>) -> T {
    r.unwrap_or_else(|e| die(format!("write failed: {e}")))
}

fn build_models(hmms: &[Hmm], first_idx: usize, isa: Isa, threads: usize) -> Vec<ModelCtx> {
    let n = hmms.len();
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<ModelCtx>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads.min(n).max(1) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                *slots[i].lock().unwrap() = Some(ModelCtx::new(first_idx + i, &hmms[i], isa));
            });
        }
    });
    slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect()
}

/// Target sequence database, streamed with a read-ahead thread and cached in RAM when within budget.
struct SeqDb {
    path: String,
    batch_res: usize,
    cache_cap: usize,
    cache: Option<Vec<Arc<SeqBatch>>>,
}

impl SeqDb {
    fn new(path: String, batch_res: usize, cache_cap: usize) -> Self {
        SeqDb { path, batch_res, cache_cap, cache: None }
    }

    fn for_each(&mut self, threads: usize, mut f: impl FnMut(Arc<SeqBatch>)) {
        if let Some(c) = &self.cache {
            for b in c {
                f(b.clone());
            }
            return;
        }
        let mut cache: Option<Vec<Arc<SeqBatch>>> = if self.cache_cap > 0 { Some(Vec::new()) } else { None };
        let mut cached_res = 0usize;

        // Open the database file once (when not stdin) so parallel `pread` uses `fstat` on the
        // opened descriptor and any fallback shares the exact same fd at offset 0 (zero TOCTOU).
        let open_file: Option<std::fs::File> = if self.path == "-" {
            None
        } else {
            Some(
                std::fs::File::open(&self.path).unwrap_or_else(|e| {
                    die(format!("Failed to open sequence file {} for reading: {e}", self.path))
                }),
            )
        };

        // Fast path: direct `pread` parallel plain-FASTA parsing into compact flat-arena batches.
        if threads > 1 {
            if let Some(ref file) = open_file {
                let mut handled = false;
                match seqio::try_read_plain_fasta_parallel_file(
                    file,
                    &self.path,
                    self.batch_res,
                    threads,
                    |b| {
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
                    },
                ) {
                    Ok(true) => handled = true,
                    Ok(false) => {}
                    Err(e) => die(format!("Parse failed (sequence file {}):\n{}", self.path, e.0)),
                }
                if handled {
                    self.cache = cache;
                    return;
                }
            }
        }

        let path = self.path.clone();
        let batch_res = self.batch_res;
        let (tx, rx) = sync_channel::<SeqBatch>(1);
        std::thread::scope(|sc| {
            sc.spawn(move || {
                let mut rdr = match open_file {
                    Some(file) => FastaReader::from_file(file, &path),
                    None => FastaReader::open(&path),
                }
                .unwrap_or_else(|e| {
                    die(format!("Failed to open sequence file {path} for reading: {}", e.0))
                });
                loop {
                    let mut b = SeqBatch::default();
                    match rdr.read_batch_compact(&mut b, batch_res, usize::MAX) {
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

/// Search a slice of `hmms` against `db` (in memory-bounded groups of up to 32 models).
/// Returns `(ths, stats, nseqs, nres, timing_per_model)` in the same order as `hmms`.
fn search_hmms(
    eng: &Engine,
    hmms: &[Hmm],
    pli: &PliConfig,
    db: &mut SeqDb,
    model_budget: usize,
) -> (Vec<TopHits>, Vec<PipelineStats>, u64, u64, Timing) {
    let total = hmms.len();
    let mut all_ths: Vec<TopHits> = Vec::with_capacity(total);
    let mut all_stats: Vec<PipelineStats> = Vec::with_capacity(total);
    let mut nseqs_out = 0u64;
    let mut nres_out = 0u64;
    let sw = Stopwatch::start();

    let mut pos = 0usize;
    while pos < total {
        let mut end = pos;
        let mut bytes = 0usize;
        while end < total {
            let b = ModelCtx::approx_bytes(hmms[end].m);
            if end > pos && (bytes + b > model_budget || end - pos >= 32) {
                break;
            }
            bytes += b;
            end += 1;
        }
        let slice = &hmms[pos..end];
        let g_n = slice.len();
        let models = build_models(slice, pos, eng.isa, eng.threads);
        let cfgs: Vec<PliConfig> = (0..g_n).map(|_| pli.clone()).collect();
        let mut ths: Vec<TopHits> = (0..g_n).map(|_| TopHits::new()).collect();
        let mut stats: Vec<PipelineStats> = slice
            .iter()
            .map(|h| PipelineStats { nmodels: 1, nnodes: h.m as u64, ..Default::default() })
            .collect();
        let (mut nseqs, mut nres) = (0u64, 0u64);

        if let Some(gpu) = eng.gpu.as_ref() {
            gpupipe::reset_balance_for_group();
            let grp = gpupipe::upload_group_par(gpu, &models, eng.threads, true);
            let (ghits, gstats) = eng.post_stream(&models, &cfgs, |push| {
                db.for_each(eng.threads, |batch| {
                    nseqs += batch.n() as u64;
                    nres += batch.residues() as u64;
                    let t = Instant::now();
                    let co = gpupipe::cascade(gpu, &grp, eng.isa, eng.threads, &models, &cfgs, &batch);
                    let t_casc = t.elapsed().as_secs_f64();
                    push(batch, co, t_casc);
                });
            });
            for (g, h) in ghits {
                ths[g].push(h);
            }
            for (st, pm) in stats.iter_mut().zip(&gstats) {
                st.merge(pm);
            }
        } else {
            db.for_each(eng.threads, |batch| {
                nseqs += batch.n() as u64;
                nres += batch.residues() as u64;
                let r = eng.run(&models, &cfgs, &batch, batch.first_index);
                for (g, _s, h) in r.hits {
                    ths[g].push(h);
                }
                for (st, pm) in stats.iter_mut().zip(&r.per_model) {
                    st.merge(pm);
                }
            });
        }
        nseqs_out = nseqs;
        nres_out = nres;
        all_ths.extend(ths);
        all_stats.extend(stats);
        pos = end;
    }

    let timing = group_timing(sw.stop(), total);
    (all_ths, all_stats, nseqs_out, nres_out, timing)
}

/// Build and calibrate single-sequence HMMs for all queries in parallel.
fn build_single_seq_hmms(
    queries: &SeqBatch,
    matrix: &ScoreMatrix,
    popen: f32,
    pextend: f32,
    calib: &CalibConfig,
    isa: Isa,
    threads: usize,
) -> Vec<Hmm> {
    let bg = Bg::new();
    let cond_p = matrix.conditional_probs(&bg.f).unwrap_or_else(|e| die(e));
    let n = queries.n();
    let outer_threads = threads.min(n).max(1);
    let inner_threads = (threads / outer_threads).max(1);
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Hmm>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..outer_threads {
            sc.spawn(|| {
                crate::simd::hmmer_fp_init();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let l = queries.len[i];
                    if l == 0 {
                        die(format!("Query sequence '{}' has length 0", queries.names[i]));
                    }
                    let mut hmm = hmm_from_single_seq(
                        &queries.names[i],
                        Some(queries.descs[i].as_str()),
                        queries.dsq(i),
                        l,
                        &cond_p,
                        popen,
                        pextend,
                        &bg,
                    );
                    calibrate_hmm_mt(&mut hmm, &bg, isa, calib, inner_threads);
                    *slots[i].lock().unwrap() = Some(hmm);
                }
            });
        }
    });
    slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect()
}

/// `phmmer`: search one or more protein query sequences against a protein sequence database.
pub fn phmmer(eng: &Engine, mut ro: RunOpts) {
    let disp: DisplayOpts = ro.opts.display();
    let queries = seqio::read_all(&ro.seqfile)
        .unwrap_or_else(|e| die(format!("Failed to read query sequence file {}: {}", ro.seqfile, e.0)));
    if queries.n() == 0 {
        die(format!("Query sequence file {} contains no sequences", ro.seqfile));
    }

    io(output::write_header(&mut *ro.out, Mode::Search, &ro.opts, &ro.seqfile, &ro.seqdb));

    let hmms = build_single_seq_hmms(&queries, &ro.matrix, ro.popen, ro.pextend, &ro.calib, eng.isa, eng.threads);
    // Single-pass `phmmer` only needs to cache the target DB when queries split across >1 model group.
    let mut n_groups = 0usize;
    let mut pos = 0usize;
    while pos < hmms.len() {
        let mut end = pos;
        let mut bytes = 0usize;
        while end < hmms.len() {
            let b = ModelCtx::approx_bytes(hmms[end].m);
            if end > pos && (bytes + b > ro.model_budget || end - pos >= 32) {
                break;
            }
            bytes += b;
            end += 1;
        }
        n_groups += 1;
        pos = end;
    }
    let cache_cap = if n_groups > 1 { ro.db_cache_res } else { 0 };
    let mut db = SeqDb::new(ro.seqdb.clone(), ro.batch_res, cache_cap);
    let (ths, stats, nseqs, nres, timing) = search_hmms(eng, &hmms, &ro.pli, &mut db, ro.model_budget);

    let g_n = hmms.len();
    let has_tbl = ro.tbl.is_some();
    let has_dom = ro.dom.is_some();
    let has_pfam = ro.pfam.is_some();
    let has_msa = ro.msa_out.is_some();

    type FmtBuf = (Vec<u8>, Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>);
    let fmt_slots: Vec<Mutex<Option<FmtBuf>>> = (0..g_n).map(|_| Mutex::new(None)).collect();
    let th_slots: Vec<Mutex<TopHits>> = ths.into_iter().map(Mutex::new).collect();
    let next_f = AtomicUsize::new(0);

    std::thread::scope(|sc| {
        for _ in 0..eng.threads.min(g_n).max(1) {
            sc.spawn(|| loop {
                let g = next_f.fetch_add(1, Ordering::Relaxed);
                if g >= g_n {
                    break;
                }
                let h = &hmms[g];
                let mut st = stats[g].clone();
                st.nseqs = nseqs;
                st.nres = nres;
                let mut pli = ro.pli.clone();
                let mut th = std::mem::replace(&mut *th_slots[g].lock().unwrap(), TopHits::new());
                let mut obuf = Vec::with_capacity(8192);
                output::write_query_header(&mut obuf, Mode::Search, &h.name, h.acc.as_deref(), h.desc.as_deref(), h.m as i64).unwrap();
                th.sort_by_sortkey();
                th.threshold(&mut pli, &st);
                output::write_query_results(&mut obuf, &th, &pli, &st, &disp, Some(&timing)).unwrap();

                let first = g == 0;
                let tbuf = if has_tbl {
                    let mut b = Vec::new();
                    output::write_tabular_targets(&mut b, &h.name, h.acc.as_deref(), &th, &pli, first).unwrap();
                    Some(b)
                } else {
                    None
                };
                let dbuf = if has_dom {
                    let mut b = Vec::new();
                    output::write_tabular_domains(&mut b, &h.name, h.acc.as_deref(), &th, &pli, first).unwrap();
                    Some(b)
                } else {
                    None
                };
                let pbuf = if has_pfam {
                    let mut b = Vec::new();
                    output::write_tabular_pfam(&mut b, &h.name, h.acc.as_deref(), &th, &pli, first).unwrap();
                    Some(b)
                } else {
                    None
                };
                let mbuf = if has_msa {
                    let msa = build_msa_from_hits(&h.name, h.desc.as_deref(), h.m, None, &th);
                    if !msa.seqs.is_empty() {
                        let mut b = Vec::new();
                        write_stockholm(&mut b, &msa, "phmmer").unwrap();
                        Some(b)
                    } else {
                        None
                    }
                } else {
                    None
                };
                *fmt_slots[g].lock().unwrap() = Some((obuf, tbuf, dbuf, pbuf, mbuf));
            });
        }
    });

    for slot in fmt_slots {
        let (obuf, tbuf, dbuf, pbuf, mbuf) = slot.into_inner().unwrap().unwrap();
        io(ro.out.write_all(&obuf));
        if let (Some(w), Some(b)) = (ro.tbl.as_mut(), tbuf) {
            io(w.write_all(&b));
        }
        if let (Some(w), Some(b)) = (ro.dom.as_mut(), dbuf) {
            io(w.write_all(&b));
        }
        if let (Some(w), Some(b)) = (ro.pfam.as_mut(), pbuf) {
            io(w.write_all(&b));
        }
        if let (Some(w), Some(b)) = (ro.msa_out.as_mut(), mbuf) {
            io(w.write_all(&b));
        }
    }

    if let Some(w) = ro.tbl.as_mut() {
        io(output::write_tabular_tail(&mut **w, Mode::Search, &ro.seqfile, &ro.seqdb, &ro.opts));
    }
    if let Some(w) = ro.dom.as_mut() {
        io(output::write_tabular_tail(&mut **w, Mode::Search, &ro.seqfile, &ro.seqdb, &ro.opts));
    }
    if let Some(w) = ro.pfam.as_mut() {
        io(output::write_tabular_tail(&mut **w, Mode::Search, &ro.seqfile, &ro.seqdb, &ro.opts));
    }
    io(output::write_ok(&mut *ro.out));
}

struct JackQueryState {
    qidx: usize,
    qname: String,
    qdesc: Option<String>,
    qlen: usize,
    current_hmm: Hmm,
    prev_inc_targets: HashSet<String>,
    prev_subseqs: usize,
    converged: bool,
    out_buf: Vec<u8>,
    final_th: Option<TopHits>,
    final_pli: Option<PliConfig>,
    final_msa: Option<Msa>,
}

/// `jackhmmer`: iterative homology search (Round 1 = BLOSUM62 single-seq HMM; Rounds 2..N = MSA -> HMM).
pub fn jackhmmer(eng: &Engine, mut ro: RunOpts) {
    let disp: DisplayOpts = ro.opts.display();
    let queries = seqio::read_all(&ro.seqfile)
        .unwrap_or_else(|e| die(format!("Failed to read query sequence file {}: {}", ro.seqfile, e.0)));
    if queries.n() == 0 {
        die(format!("Query sequence file {} contains no sequences", ro.seqfile));
    }

    io(output::write_header(&mut *ro.out, Mode::Search, &ro.opts, &ro.seqfile, &ro.seqdb));

    let init_hmms = build_single_seq_hmms(&queries, &ro.matrix, ro.popen, ro.pextend, &ro.calib, eng.isa, eng.threads);
    let nq = queries.n();
    let mut states: Vec<JackQueryState> = init_hmms
        .into_iter()
        .enumerate()
        .map(|(i, hmm)| {
            let mut out_buf = Vec::with_capacity(8192);
            output::write_query_header(
                &mut out_buf,
                Mode::Search,
                &queries.names[i],
                None,
                Some(queries.descs[i].as_str()),
                queries.len[i] as i64,
            )
            .unwrap();
            out_buf.push(b'\n');
            JackQueryState {
                qidx: i,
                qname: queries.names[i].clone(),
                qdesc: if queries.descs[i].is_empty() { None } else { Some(queries.descs[i].clone()) },
                qlen: queries.len[i],
                current_hmm: hmm,
                prev_inc_targets: HashSet::new(),
                prev_subseqs: 1,
                converged: false,
                out_buf,
                final_th: None,
                final_pli: None,
                final_msa: None,
            }
        })
        .collect();

    let bg = Bg::new();
    let mut db = SeqDb::new(ro.seqdb.clone(), ro.batch_res, ro.db_cache_res);

    for iter in 1..=ro.max_iters {
        let active: Vec<usize> = states
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if !s.converged { Some(i) } else { None })
            .collect();
        if active.is_empty() {
            break;
        }

        // Write --chkhmm checkpoint for round `iter` before searching (matching stock jackhmmer)
        if let Some(prefix) = &ro.chkhmm {
            let fname = format!("{prefix}-{iter}.hmm");
            let f = File::create(&fname).unwrap_or_else(|e| die(format!("Failed to create {fname}: {e}")));
            let mut w = BufWriter::new(f);
            for &qi in &active {
                io(write_hmm_ascii(&mut w, &states[qi].current_hmm));
            }
        }

        let active_hmms: Vec<Hmm> = active.iter().map(|&qi| states[qi].current_hmm.clone()).collect();
        let (ths, stats, nseqs, nres, timing) = search_hmms(eng, &active_hmms, &ro.pli, &mut db, ro.model_budget);

        // Process each active query's round results & build next-round HMM in parallel
        let m = active.len();
        let th_slots: Vec<Mutex<TopHits>> = ths.into_iter().map(Mutex::new).collect();
        let st_slots: Vec<Mutex<Option<JackQueryState>>> = states.into_iter().map(|s| Mutex::new(Some(s))).collect();
        let chkali_bufs: Vec<Mutex<Option<Vec<u8>>>> = (0..m).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);

        let outer_threads = eng.threads.min(m).max(1);
        let inner_threads = (eng.threads / outer_threads).max(1);

        std::thread::scope(|sc| {
            for _ in 0..outer_threads {
                sc.spawn(|| {
                    crate::simd::hmmer_fp_init();
                    loop {
                        let ai = next.fetch_add(1, Ordering::Relaxed);
                        if ai >= m {
                            break;
                        }
                        let qi = active[ai];
                        let mut state = st_slots[qi].lock().unwrap().take().unwrap();
                        let mut th = std::mem::replace(&mut *th_slots[ai].lock().unwrap(), TopHits::new());
                        let mut st = stats[ai].clone();
                        st.nseqs = nseqs;
                        st.nres = nres;
                        let mut pli = ro.pli.clone();

                        th.sort_by_sortkey();
                        th.threshold(&mut pli, &st);

                        // Mark IS_NEW / IS_DROPPED against previous round's included target set
                        let mut cur_inc: HashSet<String> = HashSet::new();
                        let mut n_new = 0usize;
                        for h in &mut th.hits {
                            let is_inc = (h.flags & IS_INCLUDED) != 0;
                            let was_inc = state.prev_inc_targets.contains(&h.name);
                            if is_inc {
                                cur_inc.insert(h.name.clone());
                                if !was_inc {
                                    h.flags |= IS_NEW;
                                    n_new += 1;
                                }
                            } else if was_inc {
                                h.flags |= IS_DROPPED;
                            }
                        }
                        let n_dropped = state
                            .prev_inc_targets
                            .iter()
                            .filter(|name| !cur_inc.contains(*name))
                            .count();

                        if iter >= 2 {
                            writeln!(state.out_buf, "@@").unwrap();
                            writeln!(state.out_buf, "@@ Round:                  {iter}").unwrap();
                            writeln!(
                                state.out_buf,
                                "@@ Included in MSA:        {} subsequences (query + {} subseqs from {} targets)",
                                state.prev_subseqs,
                                state.prev_subseqs.saturating_sub(1),
                                state.prev_inc_targets.len()
                            )
                            .unwrap();
                            writeln!(state.out_buf, "@@ Model size:             {} positions", state.current_hmm.m).unwrap();
                            writeln!(state.out_buf, "@@").unwrap();
                        }

                        output::write_round_results(&mut state.out_buf, &th, &pli, &st, &disp, Some(&timing)).unwrap();

                        // Build MSA for this round (query + all included domains)
                        let msa_name = format!("{}-i{iter}", state.qname);
                        let msa = build_msa_from_hits(
                            &msa_name,
                            state.qdesc.as_deref(),
                            state.current_hmm.m,
                            Some((&state.qname, state.qdesc.as_deref(), queries.dsq(state.qidx), state.qlen)),
                            &th,
                        );
                        let new_subseqs = msa.seqs.len();

                        if ro.chkali.is_some() {
                            let mut b = Vec::new();
                            write_stockholm(&mut b, &msa, "jackhmmer").unwrap();
                            *chkali_bufs[ai].lock().unwrap() = Some(b);
                        }

                        writeln!(state.out_buf).unwrap();
                        writeln!(state.out_buf, "@@ New targets included:   {n_new}").unwrap();
                        if n_dropped > 0 {
                            writeln!(state.out_buf, "@@ Targets dropped:        {n_dropped}").unwrap();
                        }
                        writeln!(
                            state.out_buf,
                            "@@ New alignment includes: {} subseqs (was {}), including original query",
                            new_subseqs, state.prev_subseqs
                        )
                        .unwrap();

                        let converged = n_new == 0 && n_dropped == 0;
                        if converged {
                            writeln!(state.out_buf, "@@").unwrap();
                            writeln!(state.out_buf, "@@ CONVERGED (in {iter} rounds). ").unwrap();
                            writeln!(state.out_buf, "@@\n").unwrap();
                            state.converged = true;
                            state.final_th = Some(th);
                            state.final_pli = Some(pli);
                            state.final_msa = Some(msa);
                        } else if iter == ro.max_iters {
                            writeln!(state.out_buf).unwrap();
                            state.converged = true;
                            state.final_th = Some(th);
                            state.final_pli = Some(pli);
                            state.final_msa = Some(msa);
                        } else {
                            writeln!(state.out_buf, "@@ Continuing to next round.\n").unwrap();
                            state.prev_inc_targets = cur_inc;
                            state.prev_subseqs = new_subseqs;
                            let next_hmm = build_hmm_from_msa_mt(
                                &msa,
                                &msa_name,
                                state.qdesc.as_deref(),
                                &ro.build,
                                &bg,
                                eng.isa,
                                inner_threads,
                            );
                            state.current_hmm = next_hmm;
                        }
                        *st_slots[qi].lock().unwrap() = Some(state);
                    }
                });
            }
        });

        states = st_slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect();

        if let Some(prefix) = &ro.chkali {
            let fname = format!("{prefix}-{iter}.sto");
            let f = File::create(&fname).unwrap_or_else(|e| die(format!("Failed to create {fname}: {e}")));
            let mut w = BufWriter::new(f);
            for slot in chkali_bufs {
                if let Some(b) = slot.into_inner().unwrap() {
                    io(w.write_all(&b));
                }
            }
        }
    }

    // Write final outputs in exact input query order
    for (qi, state) in states.into_iter().enumerate() {
        io(ro.out.write_all(&state.out_buf));
        if let Some(msa) = &state.final_msa {
            if let Some(w) = ro.msa_out.as_mut() {
                io(write_stockholm(&mut **w, msa, "jackhmmer"));
            }
            if let Some(path) = &ro.opts.msa_out {
                io(writeln!(
                    ro.out,
                    "# Alignment of {} hits satisfying inclusion thresholds saved to: {path}",
                    msa.seqs.len()
                ));
            }
        }
        io(ro.out.write_all(b"//\n"));
        if let (Some(th), Some(pli)) = (state.final_th, state.final_pli) {
            let first = qi == 0;
            if let Some(w) = ro.tbl.as_mut() {
                io(output::write_tabular_targets(&mut **w, &state.qname, None, &th, &pli, first));
            }
            if let Some(w) = ro.dom.as_mut() {
                io(output::write_tabular_domains(&mut **w, &state.qname, None, &th, &pli, first));
            }
            if let Some(w) = ro.pfam.as_mut() {
                io(output::write_tabular_pfam(&mut **w, &state.qname, None, &th, &pli, first));
            }
        }
    }

    let _ = nq;
    if let Some(w) = ro.tbl.as_mut() {
        io(output::write_tabular_tail(&mut **w, Mode::Search, &ro.seqfile, &ro.seqdb, &ro.opts));
    }
    if let Some(w) = ro.dom.as_mut() {
        io(output::write_tabular_tail(&mut **w, Mode::Search, &ro.seqfile, &ro.seqdb, &ro.opts));
    }
    if let Some(w) = ro.pfam.as_mut() {
        io(output::write_tabular_tail(&mut **w, Mode::Search, &ro.seqfile, &ro.seqdb, &ro.opts));
    }
    io(output::write_ok(&mut *ro.out));
}
