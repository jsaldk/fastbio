//! Top-level MMseqs2-compatible modules: easy-search, easy-cluster, easy-linclust, createdb,
//! search, convertalis. Everything runs in memory; the tmpDir argument is accepted (and
//! created, as upstream does) but nothing needs to be written there.

use crate::align;
use crate::cli;
use crate::cluster;
use crate::matrix::SubMatrix;
use crate::mmdb;
use crate::params::Params;
use crate::prefilter::{self, PrefHit};
use crate::seqdb::SeqDb;
use std::io::Write;
use std::time::Instant;

pub struct Log {
    verbosity: u8,
    t0: Instant,
}

impl Log {
    pub fn new(verbosity: u8) -> Log {
        Log { verbosity, t0: Instant::now() }
    }
    pub fn info(&self, msg: &str) {
        if self.verbosity >= 3 {
            eprintln!("[{:8.3}s] {msg}", self.t0.elapsed().as_secs_f64());
        }
    }
}

fn die(msg: String) -> ! {
    eprintln!("Error: {msg}");
    std::process::exit(1);
}

/// Read and concatenate one or more FASTA files (keys continue across files); with `shuffle`
/// reorder them into upstream `createdb --shuffle 1` key order (easy-search query and target
/// DBs, plain createdb). easy-cluster/easy-linclust use `--createdb-mode 1` (no shuffle). A single MMseqs2 sequence DB input
/// is used as is (index == key order of that DB).
pub fn read_inputs(paths: &[String], m: &SubMatrix, shuffle: bool) -> Result<(SeqDb, Vec<u32>), String> {
    read_inputs_threads(paths, m, shuffle, crate::util::effective_threads(8))
}

pub fn read_inputs_threads(paths: &[String], m: &SubMatrix, shuffle: bool, threads: usize) -> Result<(SeqDb, Vec<u32>), String> {
    if paths.len() == 1 && mmdb::is_db(&paths[0]) {
        let (db, _) = mmdb::read_seq_db(&paths[0], m)?;
        let n = db.n();
        return Ok((db, vec![0; n]));
    }
    let mut all: Option<SeqDb> = None;
    let mut file_of = Vec::new();
    for (fi, p) in paths.iter().enumerate() {
        let db = mmdb::read_any_threads(p, m, threads)?;
        file_of.extend(std::iter::repeat_n(fi as u32, db.n()));
        all = Some(match all {
            None => db,
            Some(mut a) => {
                a.append(db);
                a
            }
        });
    }
    let db = all.ok_or("no input files")?;
    if db.n() == 0 {
        return Err("input contains no sequences".into());
    }
    if !shuffle {
        return Ok((db, file_of));
    }
    let n = db.n();
    let mut order = Vec::with_capacity(n);
    for s in 0..32.min(n) {
        order.extend((s..n).step_by(32));
    }
    let file_of = order.iter().map(|&i| file_of[i]).collect();
    Ok((db.into_permuted_threads(&order, m, threads), file_of))
}

/// Which workflow a parameter set is checked for.
#[derive(Clone, Copy, PartialEq)]
enum Module {
    Search,
    Linsearch,
    Linclust,
    Cluster,
}

/// Options upstream accepts but this engine does not implement: exit 1 with a clear message
/// (never run a different computation silently).
fn check_supported(p: &Params, m: Module) -> Result<(), String> {
    if p.gap_open != 11 || p.gap_extend != 1 {
        return Err(format!(
            "--gap-open {} --gap-extend {}: only 11/1 are supported (BLOSUM62 E-value statistics for other gap costs are not ported)",
            p.gap_open, p.gap_extend
        ));
    }
    if p.score_bias != 0.0 {
        return Err(format!("--score-bias {} is not supported (only 0)", p.score_bias));
    }
    if p.alignment_mode == 4 {
        return Err("--alignment-mode 4 (ungapped) is not supported".into());
    }
    let kmer_prefilter = |p: &Params| -> Result<(), String> {
        if ![0, 5, 6, 7].contains(&p.kmer_size) {
            return Err(format!("-k {}: the k-mer prefilter supports 5, 6 and 7 (0 = auto)", p.kmer_size));
        }
        Ok(())
    };
    match m {
        Module::Search => {
            if p.prefilter_mode == 0 {
                kmer_prefilter(p)?;
            } else if p.prefilter_mode > 2 {
                return Err(format!("--prefilter-mode {} is not supported (0, 1 or 2)", p.prefilter_mode));
            }
        }
        Module::Linsearch => {
            if p.pick_n_sim_kmer != 1 {
                return Err(format!("--pick-n-sim-kmer {} is not supported (only 1)", p.pick_n_sim_kmer));
            }
            if p.result_direction > 1 {
                return Err(format!("--result-direction {} is not supported (only 0 or 1)", p.result_direction));
            }
            if p.kmer_size > 30 {
                return Err(format!("-k {} is not supported for linsearch (0 = auto, or <= 30)", p.kmer_size));
            }
            if p.mask {
                return Err("--mask 1 is not supported for linsearch (use --mask 0)".into());
            }
        }
        Module::Linclust => {
            if p.mask {
                return Err("--mask 1 is not supported for linclust (upstream default --mask 0)".into());
            }
        }
        Module::Cluster => {
            if p.cluster_reassign {
                return Err("--cluster-reassign 1 is not supported".into());
            }
            if p.single_step_clustering {
                return Err("--single-step-clustering is not supported".into());
            }
            if p.cluster_steps < 1 {
                return Err("--cluster-steps must be >= 1".into());
            }
            if p.prefilter_mode != 0 {
                return Err(format!("--prefilter-mode {} is not supported for easy-cluster (only 0)", p.prefilter_mode));
            }
            kmer_prefilter(p)?;
        }
    }
    Ok(())
}

fn ensure_tmp(dir: &str) {
    if let Err(e) = std::fs::create_dir_all(dir) {
        die(format!("cannot create tmp directory {dir}: {e}"));
    }
}

/// Prefilter step for search: k-mer (mode 0) or exhaustive ungapped (mode 1, GPU when available).
pub fn run_prefilter(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool, log: &Log) -> Vec<Vec<PrefHit>> {
    let t0 = Instant::now();
    let res = match p.prefilter_mode {
        0 => prefilter::prefilter(q, t, p, same_db),
        1 => crate::ungapped::ungapped_prefilter(q, t, p, same_db),
        2 => {
            // exhaustive: every target is a candidate (upstream `fake_pref`)
            let all: Vec<PrefHit> = (0..t.n() as u32).map(|i| PrefHit { target: i, score: 0, diag: 0 }).collect();
            (0..q.n()).map(|_| all.clone()).collect()
        }
        m => die(format!("--prefilter-mode {m} is not supported")),
    };
    let hits: usize = res.iter().map(|v| v.len()).sum();
    log.info(&format!("prefilter: {} candidate pairs in {:.3}s", hits, t0.elapsed().as_secs_f64()));
    res
}

pub fn run_search(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool, log: &Log) -> Vec<Vec<align::AlnHit>> {
    if p.prefilter_mode == 2 && !crate::linsearch::will_use_gpu(q.n().saturating_mul(t.n()), p) {
        let t0 = Instant::now();
        log.info(&format!("shared exhaustive roster: {} queries x {} targets", q.n(), t.n()));
        let res = align::exhaustive(q, t, p, same_db);
        let hits: usize = res.iter().map(|v| v.len()).sum();
        log.info(&format!("align: {} hits in {:.3}s", hits, t0.elapsed().as_secs_f64()));
        return res;
    }
    let pref = run_prefilter(q, t, p, same_db, log);
    let t0 = Instant::now();
    let res = crate::linsearch::align_with_device(q, t, &pref, p, same_db, &align::AlignOpts::default());
    let hits: usize = res.iter().map(|v| v.len()).sum();
    log.info(&format!("align: {} hits in {:.3}s", hits, t0.elapsed().as_secs_f64()));
    res
}

fn cli_linsearch(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool, log: &Log) -> Vec<Vec<align::AlnHit>> {
    let Some(dir) = std::env::var_os("FASTBIO_LINSEARCH_TRACE") else {
        return crate::linsearch::run_linsearch(q, t, p, same_db, log);
    };
    let dir = std::path::Path::new(&dir);
    crate::linsearch::run_linsearch_traced(q, t, p, same_db, log, Some(dir))
        .unwrap_or_else(|e| die(format!("FASTBIO_LINSEARCH_TRACE {}: {e}", dir.display())))
}

pub fn easy_linsearch(args: &[String]) {
    let parsed = cli::parse(args, Params::easy_linsearch()).unwrap_or_else(|e| die(e));
    let pos = &parsed.positional;
    if pos.len() < 4 {
        die("usage: easy-linsearch <query.fasta[.gz]> [...] <target.fasta[.gz]|targetDB> <alignmentFile> <tmpDir> [options]".into());
    }
    let mut p = parsed.params;
    p.threads = crate::util::effective_threads(p.threads);
    check_supported(&p, Module::Linsearch).unwrap_or_else(|e| die(e));
    if p.device == "gpu" && crate::gpu::gpu_available().is_none() {
        die(format!(
            "--device gpu requested but no usable CUDA GPU was found ({})",
            crate::gpu::gpu_unavailable_reason().unwrap_or_default()
        ));
    }
    let log = Log::new(p.verbosity);
    if align::check_format(&p).unwrap_or_else(|e| die(e)) {
        log.info("Alignment backtraces will be computed, since they were requested by output format.");
        p.add_backtrace = true;
    }
    let tmp = &pos[pos.len() - 1];
    let out = &pos[pos.len() - 2];
    let target = &pos[pos.len() - 3];
    let queries = &pos[..pos.len() - 3];
    ensure_tmp(tmp);
    let m = SubMatrix::blosum62(2.0, 0.0);
    let (q, _) = read_inputs_threads(queries, &m, false, p.threads).unwrap_or_else(|e| die(e));
    let (t, _) = read_inputs_threads(std::slice::from_ref(target), &m, false, p.threads).unwrap_or_else(|e| die(e));
    log.info(&format!("read {} queries, {} targets ({} residues)", q.n(), t.n(), t.total_residues()));
    let res = cli_linsearch(&q, &t, &p, false, &log);
    let t0 = Instant::now();
    let f = std::fs::File::create(out).unwrap_or_else(|e| die(format!("cannot create {out}: {e}")));
    let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
    align::write_m8(&mut w, &q, &t, &res, &p).and_then(|_| w.flush()).unwrap_or_else(|e| die(format!("write {out}: {e}")));
    log.info(&format!("convertalis: wrote {out} in {:.3}s", t0.elapsed().as_secs_f64()));
}

pub fn linsearch(args: &[String]) {
    let parsed = cli::parse(args, Params::linsearch()).unwrap_or_else(|e| die(e));
    let pos = &parsed.positional;
    if pos.len() != 4 {
        die("usage: linsearch <i:queryDB> <i:targetDB> <o:alignmentDB> <tmpDir> [options]".into());
    }
    let mut p = parsed.params;
    p.threads = crate::util::effective_threads(p.threads);
    check_supported(&p, Module::Linsearch).unwrap_or_else(|e| die(e));
    if p.device == "gpu" && crate::gpu::gpu_available().is_none() {
        die(format!(
            "--device gpu requested but no usable CUDA GPU was found ({})",
            crate::gpu::gpu_unavailable_reason().unwrap_or_default()
        ));
    }
    let log = Log::new(p.verbosity);
    ensure_tmp(&pos[3]);
    let m = SubMatrix::blosum62(2.0, 0.0);
    let (q, qkeys) = mmdb::read_seq_db(&pos[0], &m).unwrap_or_else(|e| die(e));
    let (t, tkeys) = mmdb::read_seq_db(&pos[1], &m).unwrap_or_else(|e| die(e));
    let same = pos[0] == pos[1];
    let res = cli_linsearch(&q, &t, &p, same, &log);
    let mut w = mmdb::DbWriter::create(&pos[2], mmdb::DBTYPE_ALIGNMENT_RES).unwrap_or_else(|e| die(e));
    let mut buf = Vec::new();
    for (qi, hits) in res.iter().enumerate() {
        buf.clear();
        for h in hits {
            align::write_result_line(&mut buf, h, tkeys[h.target as usize]);
        }
        w.write(qkeys[qi], &buf).unwrap_or_else(|e| die(e));
    }
    w.close().unwrap_or_else(|e| die(e));
}

pub fn easy_search(args: &[String]) {
    let parsed = cli::parse(args, Params::easy_search()).unwrap_or_else(|e| die(e));
    let pos = &parsed.positional;
    if pos.len() < 4 {
        die("usage: easy-search <query.fasta[.gz]> [...] <target.fasta[.gz]|targetDB> <alignmentFile> <tmpDir> [options]".into());
    }
    let mut p = parsed.params;
    p.threads = crate::util::effective_threads(p.threads);
    check_supported(&p, Module::Search).unwrap_or_else(|e| die(e));
    if p.device == "gpu" && crate::gpu::gpu_available().is_none() {
        die(format!(
            "--device gpu requested but no usable CUDA GPU was found ({})",
            crate::gpu::gpu_unavailable_reason().unwrap_or_default()
        ));
    }
    let log = Log::new(p.verbosity);
    if align::check_format(&p).unwrap_or_else(|e| die(e)) {
        log.info("Alignment backtraces will be computed, since they were requested by output format.");
        p.add_backtrace = true;
    }
    let tmp = &pos[pos.len() - 1];
    let out = &pos[pos.len() - 2];
    let target = &pos[pos.len() - 3];
    let queries = &pos[..pos.len() - 3];
    ensure_tmp(tmp);
    let m = SubMatrix::blosum62(2.0, 0.0);
    let (q, _) = read_inputs_threads(queries, &m, true, p.threads).unwrap_or_else(|e| die(e));
    let (t, _) = read_inputs_threads(std::slice::from_ref(target), &m, true, p.threads).unwrap_or_else(|e| die(e));
    log.info(&format!("read {} queries, {} targets ({} residues)", q.n(), t.n(), t.total_residues()));
    let res = run_search(&q, &t, &p, false, &log);
    let t0 = Instant::now();
    let f = std::fs::File::create(out).unwrap_or_else(|e| die(format!("cannot create {out}: {e}")));
    let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
    align::write_m8(&mut w, &q, &t, &res, &p).and_then(|_| w.flush()).unwrap_or_else(|e| die(format!("write {out}: {e}")));
    log.info(&format!("convertalis: wrote {out} in {:.3}s", t0.elapsed().as_secs_f64()));
}

fn easy_cluster_common(args: &[String], linclust: bool) {
    let defaults = if linclust { cluster::easy_linclust_params() } else { cluster::easy_cluster_params() };
    let parsed = cli::parse(args, defaults).unwrap_or_else(|e| die(e));
    let pos = &parsed.positional;
    if pos.len() < 3 {
        die(format!("usage: {} <i:fastaFile1[.gz]> ... <o:clusterPrefix> <tmpDir> [options]", if linclust { "easy-linclust" } else { "easy-cluster" }));
    }
    let mut p = parsed.params;
    p.threads = crate::util::effective_threads(p.threads);
    if linclust {
        cluster::linclust_automagic(&mut p, parsed.set.iter().any(|o| o == "--cluster-mode"));
        check_supported(&p, Module::Linclust).unwrap_or_else(|e| die(e));
    } else {
        cluster::cluster_automagic(&mut p, &cluster::ClusterAutoSet::from_options(&parsed.set));
        check_supported(&p, Module::Cluster).unwrap_or_else(|e| die(e));
    }
    if p.device == "gpu" && crate::gpu::gpu_available().is_none() {
        die(format!(
            "--device gpu requested but no usable CUDA GPU was found ({})",
            crate::gpu::gpu_unavailable_reason().unwrap_or_default()
        ));
    }
    let log = Log::new(p.verbosity);
    let tmp = &pos[pos.len() - 1];
    let prefix = &pos[pos.len() - 2];
    ensure_tmp(tmp);
    let m = SubMatrix::blosum62(2.0, 0.0);
    let (db, _) = read_inputs_threads(&pos[..pos.len() - 2], &m, false, p.threads).unwrap_or_else(|e| die(e));
    log.info(&format!("read {} sequences ({} residues)", db.n(), db.total_residues()));
    let t0 = Instant::now();
    let c = if linclust { cluster::linclust(&db, &p) } else { cluster::cascaded_cluster(&db, &p) };
    log.info(&format!("clustering done in {:.3}s", t0.elapsed().as_secs_f64()));
    cluster::write_easy_outputs(&db, &c, prefix).unwrap_or_else(|e| die(format!("write {prefix}_*: {e}")));
    log.info("wrote outputs");
}

pub fn easy_cluster(args: &[String]) {
    easy_cluster_common(args, false)
}

pub fn easy_linclust(args: &[String]) {
    easy_cluster_common(args, true)
}

pub fn createdb(args: &[String]) {
    let parsed = cli::parse(args, Params::default()).unwrap_or_else(|e| die(e));
    let pos = &parsed.positional;
    if pos.len() < 2 {
        die("usage: createdb <i:fastaFile1[.gz]> ... <o:sequenceDB> [options]".into());
    }
    let m = SubMatrix::blosum62(2.0, 0.0);
    let inputs = &pos[..pos.len() - 1];
    let shuffle = !(args.windows(2).any(|w| w[0] == "--createdb-mode" && w[1] == "1")
        || parsed.set.iter().any(|o| o == "--shuffle") && args.windows(2).any(|w| w[0] == "--shuffle" && w[1] == "0"));
    let (db, file_of) = read_inputs(inputs, &m, shuffle).unwrap_or_else(|e| die(e));
    mmdb::write_seq_db(&pos[pos.len() - 1], &db, &file_of, inputs).unwrap_or_else(|e| die(e));
}

pub fn search(args: &[String]) {
    let parsed = cli::parse(args, Params::easy_search()).unwrap_or_else(|e| die(e));
    let pos = &parsed.positional;
    if pos.len() != 4 {
        die("usage: search <i:queryDB> <i:targetDB> <o:alignmentDB> <tmpDir> [options]".into());
    }
    let mut p = parsed.params;
    p.threads = crate::util::effective_threads(p.threads);
    check_supported(&p, Module::Search).unwrap_or_else(|e| die(e));
    if p.device == "gpu" && crate::gpu::gpu_available().is_none() {
        die(format!(
            "--device gpu requested but no usable CUDA GPU was found ({})",
            crate::gpu::gpu_unavailable_reason().unwrap_or_default()
        ));
    }
    let log = Log::new(p.verbosity);
    ensure_tmp(&pos[3]);
    let m = SubMatrix::blosum62(2.0, 0.0);
    let (q, qkeys) = mmdb::read_seq_db(&pos[0], &m).unwrap_or_else(|e| die(e));
    let (t, tkeys) = mmdb::read_seq_db(&pos[1], &m).unwrap_or_else(|e| die(e));
    let same = pos[0] == pos[1];
    let res = run_search(&q, &t, &p, same, &log);
    let mut w = mmdb::DbWriter::create(&pos[2], mmdb::DBTYPE_ALIGNMENT_RES).unwrap_or_else(|e| die(e));
    let mut buf = Vec::new();
    for (qi, hits) in res.iter().enumerate() {
        buf.clear();
        for h in hits {
            align::write_result_line(&mut buf, h, tkeys[h.target as usize]);
        }
        w.write(qkeys[qi], &buf).unwrap_or_else(|e| die(e));
    }
    w.close().unwrap_or_else(|e| die(e));
}

pub fn convertalis(args: &[String]) {
    let parsed = cli::parse(args, Params::easy_search()).unwrap_or_else(|e| die(e));
    let pos = &parsed.positional;
    if pos.len() != 4 {
        die("usage: convertalis <i:queryDb> <i:targetDb> <i:alignmentDB> <o:alignmentFile> [options]".into());
    }
    let p = parsed.params;
    check_supported(&p, Module::Search).unwrap_or_else(|e| die(e));
    align::check_format(&p).unwrap_or_else(|e| die(e));
    let m = SubMatrix::blosum62(2.0, 0.0);
    let (q, qkeys) = mmdb::read_seq_db(&pos[0], &m).unwrap_or_else(|e| die(e));
    let other = if pos[0] == pos[1] {
        None
    } else {
        Some(mmdb::read_seq_db(&pos[1], &m).unwrap_or_else(|e| die(e)))
    };
    let (t, tkeys) = match &other {
        Some((db, keys)) => (db, keys),
        None => (&q, &qkeys),
    };
    let res = align::read_result_db(&pos[2], &qkeys, tkeys).unwrap_or_else(|e| die(e));
    let f = std::fs::File::create(&pos[3]).unwrap_or_else(|e| die(format!("cannot create {}: {e}", pos[3])));
    let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
    align::write_m8(&mut w, &q, t, &res, &p).and_then(|_| w.flush()).unwrap_or_else(|e| die(format!("write: {e}")));
}
