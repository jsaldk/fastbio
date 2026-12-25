//! lolalign-fast: native probabilistic LoL-align structure search (pairwise and batch).

mod ffi;
mod gpu;
mod inflate;
mod output;
mod prep;
mod search;
mod structure;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "lolalign-fast — native LoL-align (probabilistic local-alignment structure search)

Usage:
  lolalign-fast QUERY TARGET -o OUT.m8 [options]
  lolalign-fast easy-search QUERY TARGET OUT.m8 TMPDIR [options]   (Foldseek-compatible)

QUERY/TARGET: a PDB/mmCIF file (optionally .gz), a directory (searched recursively) or a .tsv list of files.

Options:
  --threads N               CPU threads (default: all available)
  --device auto|cuda|cpu    compute device (default auto: CUDA if a GPU is usable, else CPU)
  --format-output COLS      comma-separated columns (default: query,target,fident,alnlen,mismatch,gapopen,
                            qstart,qend,tstart,tend,evalue,bits); evalue = normalised LoLscore,
                            bits/prob = homology probability (0-1)
  --lolalign-multidomain 0|1  multi-domain mode (default 1, as in Foldseek)
  --alignment-type 3        accepted for compatibility (only 3 = LoL-align is implemented)
  -v N                      verbosity (0 quiet, >=3 timing to stderr)
  -h, --help                this help
Accepted and ignored (all pairs are always aligned): --exhaustive-search, -e, --max-seqs, -s, -c, --cov-mode,
  --min-seq-id, --prefilter-mode, --tmscore-threshold, --chain-name-mode, --remove-tmp-files, --gpu, ...
";

struct Opts {
    query: PathBuf,
    target: PathBuf,
    out: PathBuf,
    threads: usize,
    device: String,
    format: String,
    multidomain: bool,
    verbose: u32,
    pairs: Option<PathBuf>,
}

fn die(msg: &str) -> ! {
    eprintln!("lolalign-fast: error: {}", msg);
    std::process::exit(1);
}

const IGNORED_WITH_VALUE: &[&str] = &[
    "--exhaustive-search", "-e", "--max-seqs", "-s", "-c", "--cov-mode", "--min-seq-id", "--prefilter-mode",
    "--tmscore-threshold", "--tmalign-type", "--tmalign-fast", "--chain-name-mode", "--remove-tmp-files",
    "--gpu", "--gpu-server", "--max-accept", "--max-rejected", "--seq-id-mode", "--alignment-mode",
    "--split-memory-limit", "--db-load-mode", "--compressed", "--candidate-seeds", "--refine-seeds",
    "--sort-by-structure-bits", "--mask-bfactor-threshold", "--prostt5-model", "--input-format",
    "--model-name-mode", "--write-lookup", "--file-include", "--file-exclude", "--lddt-threshold",
    "--alignment-output-mode", "--format-mode", "--exact-tmscore", "--num-iterations", "--cluster-search",
    "--min-aln-len", "--sub-mat", "--mask", "--comp-bias-corr", "--seed-sub-mat", "-k", "--k-score",
    "--max-seq-len", "--split", "--split-mode", "--diag-score", "--zdrop", "--add-self-matches",
];

fn parse_args() -> Opts {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", USAGE);
        std::process::exit(if args.is_empty() { 1 } else { 0 });
    }
    if args.iter().any(|a| a == "--gpu-selftest") {
        match gpu::selftest(1 << 30) {
            Ok(n) => { println!("gpu selftest: {} mismatches in {} expf/logf evaluations", n, 3u64 << 30); std::process::exit(if n == 0 { 0 } else { 1 }); }
            Err(e) => { eprintln!("lolalign-fast: gpu selftest unavailable: {}", e); std::process::exit(2); }
        }
    }
    if args.iter().any(|a| a == "--version") {
        println!("lolalign-fast {}", env!("CARGO_PKG_VERSION"));
        std::process::exit(0);
    }
    let mut pos: Vec<String> = Vec::new();
    let mut o = Opts {
        query: PathBuf::new(),
        target: PathBuf::new(),
        out: PathBuf::new(),
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        device: "auto".into(),
        format: output::DEFAULT_FORMAT.into(),
        multidomain: true,
        verbose: 1,
        pairs: None,
    };
    let mut out_flag: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let val = |i: usize| -> String { args.get(i + 1).cloned().unwrap_or_else(|| die(&format!("{} needs a value", a))) };
        match a.as_str() {
            "-o" | "--output" => { out_flag = Some(PathBuf::from(val(i))); i += 2; }
            "--threads" | "-t" => {
                o.threads = val(i).parse().unwrap_or_else(|_| die("--threads expects a positive integer"));
                if o.threads == 0 { die("--threads must be >= 1"); }
                i += 2;
            }
            "--device" => {
                o.device = val(i);
                if !matches!(o.device.as_str(), "auto" | "cuda" | "cpu") { die("--device must be auto, cuda or cpu"); }
                i += 2;
            }
            "--format-output" => { o.format = val(i); i += 2; }
            "--lolalign-multidomain" => {
                o.multidomain = match val(i).as_str() { "0" => false, "1" => true, _ => die("--lolalign-multidomain must be 0 or 1") };
                i += 2;
            }
            "--alignment-type" => {
                if val(i) != "3" { die("only --alignment-type 3 (LoL-align) is implemented"); }
                i += 2;
            }
            "-v" => { o.verbose = val(i).parse().unwrap_or(1); i += 2; }
            "--pairs" => { o.pairs = Some(PathBuf::from(val(i))); i += 2; }
            s if IGNORED_WITH_VALUE.contains(&s) => { i += 2; }
            s if s.starts_with('-') && s.len() > 1 => die(&format!("unknown option {}", s)),
            _ => { pos.push(a.clone()); i += 1; }
        }
    }
    if pos.first().map(|s| s == "easy-search").unwrap_or(false) {
        if pos.len() != 5 { die("easy-search needs QUERY TARGET OUT TMPDIR"); }
        o.query = PathBuf::from(&pos[1]);
        o.target = PathBuf::from(&pos[2]);
        o.out = PathBuf::from(&pos[3]);
    } else {
        if pos.len() != 2 { die("expected QUERY TARGET (see --help)"); }
        o.query = PathBuf::from(&pos[0]);
        o.target = PathBuf::from(&pos[1]);
        o.out = out_flag.unwrap_or_else(|| die("missing -o OUT"));
    }
    o
}

fn load_set(path: &Path, threads: usize) -> Vec<prep::Prepared> {
    if !path.exists() { die(&format!("{}: no such file or directory", path.display())); }
    let files = structure::collect_inputs(path);
    let next = std::sync::atomic::AtomicUsize::new(0);
    type LoadSlot = std::sync::Mutex<Option<Result<Vec<prep::Prepared>, String>>>;
    let slots: Vec<LoadSlot> = files.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.min(files.len()).max(1) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= files.len() { break; }
                let r = structure::read_structure(&files[k]).and_then(|chains| {
                    chains.into_iter().map(prep::prepare).collect::<Result<Vec<_>, String>>()
                });
                *slots[k].lock().unwrap() = Some(r);
            });
        }
    });
    let mut out = Vec::new();
    let mut skipped = 0;
    for (f, s) in files.iter().zip(slots) {
        match s.into_inner().unwrap().unwrap() {
            Ok(v) => out.extend(v),
            Err(e) => {
                // unreadable / non-structure files are skipped like the reference createdb; CA-only chains are fatal
                if e.contains("C-alpha-only") { die(&e); }
                skipped += 1;
                eprintln!("lolalign-fast: warning: skipping {}: {}", f.display(), e);
            }
        }
    }
    if out.is_empty() { die(&format!("{}: no protein chains found", path.display())); }
    let _ = skipped;
    out
}

fn same_input(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

fn main() {
    let o = parse_args();
    let isa = unsafe { ffi::lol_init() };
    if isa < 0 { die("LOLALIGN_ISA requests a CPU level this machine does not support"); }
    let cols = output::parse_format(&o.format).unwrap_or_else(|e| die(&e));
    let want_cigar = output::needs_cigar(&cols);
    let t0 = Instant::now();
    let same_db = same_input(&o.query, &o.target);
    let queries = load_set(&o.query, o.threads);
    let targets_owned;
    let targets: &[prep::Prepared] = if same_db { &queries } else { targets_owned = load_set(&o.target, o.threads); &targets_owned };
    let t_load = t0.elapsed().as_secs_f64();
    let pairs: Option<Vec<(u32, u32)>> = o.pairs.as_ref().map(|p| read_pairs(p, &queries, targets));
    let job = search::Job { queries: &queries, targets, same_db: same_db && pairs.is_none(), multidomain: o.multidomain, want_cigar, threads: o.threads };
    let t1 = Instant::now();
    let mut device_used = "cpu";
    let mut results = None;
    if o.device != "cpu" && pairs.is_none() {
        match gpu::run(&job, o.verbose) {
            Ok(r) => { results = Some(r); device_used = "cuda"; }
            Err(e) => {
                if o.device == "cuda" { die(&format!("CUDA requested but unavailable: {}", e)); }
                if o.verbose >= 3 { eprintln!("lolalign-fast: GPU unavailable ({}), using CPU", e); }
            }
        }
    }
    let (mut hits, stats) = match results {
        Some(r) => (r, ffi::lol_stats::default()),
        None => search::run_cpu(&job, pairs.as_deref()),
    };
    let t_align = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let f = std::fs::File::create(&o.out).unwrap_or_else(|e| die(&format!("{}: {}", o.out.display(), e)));
    let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
    let mut line = String::with_capacity(1 << 16);
    let mut npairs = 0usize;
    for (qi, h) in hits.iter_mut().enumerate() {
        output::sort_hits(h, targets);
        line.clear();
        for x in h.iter() {
            output::write_hit(&mut line, &cols, &queries[qi], &targets[x.target as usize], x);
        }
        npairs += h.len();
        w.write_all(line.as_bytes()).unwrap_or_else(|e| die(&format!("write failed: {}", e)));
    }
    w.flush().unwrap_or_else(|e| die(&format!("write failed: {}", e)));
    if o.verbose >= 3 {
        eprintln!(
            "lolalign-fast: device={} isa={} threads={} queries={} targets={} pairs={} load={:.3}s align={:.3}s ({:.1} pairs/s) write={:.3}s fwbw_calls={} fwbw_cells={} mlp={} iters={}",
            device_used, isa, o.threads, queries.len(), targets.len(), npairs, t_load, t_align,
            npairs as f64 / t_align.max(1e-9), t2.elapsed().as_secs_f64(), stats.fwbw_calls, stats.fwbw_cells, stats.mlp_evals, stats.iters
        );
    }
}

/// Optional explicit pair list (query-name TAB target-name per line), for parity tests.
fn read_pairs(p: &Path, q: &[prep::Prepared], t: &[prep::Prepared]) -> Vec<(u32, u32)> {
    let txt = std::fs::read_to_string(p).unwrap_or_else(|e| die(&format!("{}: {}", p.display(), e)));
    let qi: std::collections::HashMap<&str, u32> = q.iter().enumerate().map(|(i, x)| (x.name.as_str(), i as u32)).collect();
    let ti: std::collections::HashMap<&str, u32> = t.iter().enumerate().map(|(i, x)| (x.name.as_str(), i as u32)).collect();
    txt.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split('\t');
            let a = it.next().unwrap_or("");
            let b = it.next().unwrap_or("");
            (*qi.get(a).unwrap_or_else(|| die(&format!("unknown query {}", a))), *ti.get(b).unwrap_or_else(|| die(&format!("unknown target {}", b))))
        })
        .collect()
}
