mod fp;
mod smiles;

use fp::{
    has_hw_popcnt, knn_search, knn_search_ref, tanimoto_matrix_ref, tanimoto_pairs,
    tanimoto_summary, FpStore,
};
use smiles::{generate_synthetic_smiles, morgan_fingerprint_words, parse_smiles};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

impl DeviceMode {
    fn as_str(self) -> &'static str {
        match self {
            DeviceMode::Cpu => "cpu",
            DeviceMode::Gpu => "gpu",
            DeviceMode::Auto => "auto",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputFormat {
    Auto,
    Smi,
    Hex,
}

struct CliArgs {
    command: String,
    input: Option<String>,
    query: Option<String>,
    target: Option<String>,
    input_format: InputFormat,
    synthetic: Option<usize>,
    seed: u64,
    bits: usize,
    radius: usize,
    k: usize,
    threshold: f64,
    threads: usize,
    device: DeviceMode,
    include_self: bool,
    summary: bool,
    out: Option<String>,
    json: bool,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(1)
}

fn print_help() {
    println!(
        "\
rdkit-fast {VERSION}
Zero-dependency Rust accelerator for bulk Morgan circular fingerprints,
POPCNT Tanimoto similarity matrices, and deterministic top-k kNN search.

USAGE:
  rdkit-fast <COMMAND> [OPTIONS]

COMMANDS:
  morgan      Generate folded Morgan circular fingerprints from SMILES
  tanimoto    Compute all-vs-all or query-vs-target Tanimoto similarity
  knn         Compute deterministic top-k nearest neighbors by Tanimoto
  smoke       Run built-in Morgan invariance and exact Tanimoto/kNN parity checks

OPTIONS:
  --input PATH            Input SMILES (.smi/.tsv) or hex fingerprint file
  --query PATH            Query file for query-vs-target tanimoto/knn
  --target PATH           Target file for query-vs-target tanimoto/knn
  --input-format FMT      auto|smi|hex (default: auto)
  --synthetic N           Generate N deterministic synthetic inputs
  --seed N                RNG seed for --synthetic (default: 42)
  --bits N                Fingerprint length: 1024 or 2048 (default: 2048)
  --radius N              Morgan circular radius (default: 2, ECFP4)
  --k N                   Neighbors per query for knn (default: 10)
  --threshold F           Minimum Tanimoto similarity threshold (default: 0.0)
  --threads N             Worker threads (default: min(ncpus, 8), max 64)
  --device cpu|gpu|auto   Execution device (default: cpu; GPU falls back to cpu)
  --include-self          Include (i, i) pairs in self-search
  --summary               Emit full-scan summary and checksum instead of all pairs
  --out PATH              Write output to PATH instead of stdout
  --json                  Emit structured JSON output
  -V, --version           Print version and exit
  -h, --help              Print help and exit"
    );
}

fn parse_args(args: &[String]) -> Result<Option<CliArgs>, String> {
    if args.is_empty() {
        return Err("missing subcommand (expected morgan|tanimoto|knn|smoke)".to_string());
    }
    match args[0].as_str() {
        "-h" | "--help" => {
            print_help();
            return Ok(None);
        }
        "-V" | "--version" => {
            println!("rdkit-fast {VERSION}");
            return Ok(None);
        }
        _ => {}
    }

    let command = args[0].clone();
    if !matches!(command.as_str(), "morgan" | "tanimoto" | "knn" | "smoke") {
        return Err(format!("unknown subcommand '{command}'"));
    }

    let mut cfg = CliArgs {
        command,
        input: None,
        query: None,
        target: None,
        input_format: InputFormat::Auto,
        synthetic: None,
        seed: 42,
        bits: 2048,
        radius: 2,
        k: 10,
        threshold: 0.0,
        threads: default_threads(),
        device: DeviceMode::Cpu,
        include_self: false,
        summary: false,
        out: None,
        json: false,
    };

    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("rdkit-fast {VERSION}");
                return Ok(None);
            }
            "--input" => cfg.input = Some(next_val(&mut i, flag)?),
            "--query" => cfg.query = Some(next_val(&mut i, flag)?),
            "--target" => cfg.target = Some(next_val(&mut i, flag)?),
            "--input-format" => {
                let v = next_val(&mut i, flag)?;
                cfg.input_format = match v.as_str() {
                    "auto" => InputFormat::Auto,
                    "smi" | "smiles" => InputFormat::Smi,
                    "hex" | "fps" => InputFormat::Hex,
                    _ => return Err(format!("invalid --input-format '{v}'")),
                };
            }
            "--synthetic" => {
                let v = next_val(&mut i, flag)?;
                let n: usize = v.parse().map_err(|_| format!("invalid --synthetic '{v}'"))?;
                if n == 0 {
                    return Err("--synthetic must be >= 1".to_string());
                }
                cfg.synthetic = Some(n);
            }
            "--seed" => {
                let v = next_val(&mut i, flag)?;
                cfg.seed = v.parse().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--bits" => {
                let v = next_val(&mut i, flag)?;
                let b: usize = v.parse().map_err(|_| format!("invalid --bits '{v}'"))?;
                if b != 1024 && b != 2048 {
                    return Err(format!("unsupported --bits {b}; expected 1024 or 2048"));
                }
                cfg.bits = b;
            }
            "--radius" => {
                let v = next_val(&mut i, flag)?;
                cfg.radius = v.parse().map_err(|_| format!("invalid --radius '{v}'"))?;
            }
            "--k" => {
                let v = next_val(&mut i, flag)?;
                cfg.k = v.parse().map_err(|_| format!("invalid --k '{v}'"))?;
                if cfg.k == 0 {
                    return Err("--k must be >= 1".to_string());
                }
            }
            "--threshold" => {
                let v = next_val(&mut i, flag)?;
                let t: f64 = v.parse().map_err(|_| format!("invalid --threshold '{v}'"))?;
                if !(0.0..=1.0).contains(&t) {
                    return Err(format!("--threshold {t} out of [0.0, 1.0]"));
                }
                cfg.threshold = t;
            }
            "--threads" => {
                let v = next_val(&mut i, flag)?;
                let t: usize = v.parse().map_err(|_| format!("invalid --threads '{v}'"))?;
                if t == 0 || t > 64 {
                    return Err(format!("--threads {t} out of [1, 64]"));
                }
                cfg.threads = t;
            }
            "--device" => {
                let v = next_val(&mut i, flag)?;
                cfg.device = match v.as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{v}'; expected cpu|gpu|auto")),
                };
            }
            "--include-self" => cfg.include_self = true,
            "--summary" => cfg.summary = true,
            "--out" => cfg.out = Some(next_val(&mut i, flag)?),
            "--json" => cfg.json = true,
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    Ok(Some(cfg))
}

fn open_writer(out_path: &Option<String>) -> Result<Box<dyn Write>, String> {
    match out_path {
        Some(p) => {
            let f = File::create(p).map_err(|e| format!("failed to create '{p}': {e}"))?;
            Ok(Box::new(BufWriter::new(f)))
        }
        None => Ok(Box::new(BufWriter::new(std::io::stdout().lock()))),
    }
}

fn resolve_device(mode: DeviceMode) -> (&'static str, bool) {
    match mode {
        DeviceMode::Cpu => ("cpu", false),
        DeviceMode::Auto => ("cpu", false),
        DeviceMode::Gpu => {
            eprintln!("note: GPU/CUDA backend not built in std-only rdkit-fast; falling back to cpu");
            ("cpu", true)
        }
    }
}

fn detect_format(path: &str, requested: InputFormat) -> InputFormat {
    if requested != InputFormat::Auto {
        return requested;
    }
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".fps") || lower.ends_with(".hex") {
        InputFormat::Hex
    } else {
        InputFormat::Smi
    }
}

fn load_smiles_file(path: &str) -> Result<Vec<(String, String)>, String> {
    let f = File::open(path).map_err(|e| format!("failed to open '{path}': {e}"))?;
    let reader = BufReader::new(f);
    let mut records = Vec::new();
    for (lineno, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("read error at line {}: {e}", lineno + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let smi = parts.next().unwrap().to_string();
        let id = parts
            .next()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("MOL_{:06}", records.len()));
        records.push((id, smi));
    }
    Ok(records)
}

fn compute_morgan_store(
    records: &[(String, String)],
    radius: usize,
    n_bits: usize,
    threads: usize,
) -> Result<FpStore, String> {
    let n = records.len();
    let wlen = n_bits / 64;
    let t = threads.max(1).min(n.max(1));
    let chunk_size = n.div_ceil(t);

    type ChunkResult = Result<Vec<(String, Vec<u64>)>, String>;
    let chunks: Vec<ChunkResult> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(t);
        for tid in 0..t {
            let start = tid * chunk_size;
            let end = (start + chunk_size).min(n);
            if start >= end {
                continue;
            }
            let slice = &records[start..end];
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(slice.len());
                for (id, smi) in slice {
                    let mol = parse_smiles(smi)
                        .map_err(|e| format!("invalid SMILES for '{id}': {e}"))?;
                    let mut words = vec![0u64; wlen];
                    morgan_fingerprint_words(&mol, radius, n_bits, &mut words);
                    local.push((id.clone(), words));
                }
                Ok(local)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut store = FpStore::new(n_bits)?;
    for chunk_res in chunks {
        for (id, words) in chunk_res? {
            store.push(id, &words);
        }
    }
    Ok(store)
}

fn load_store(
    path: &str,
    requested_fmt: InputFormat,
    n_bits: usize,
    radius: usize,
    threads: usize,
) -> Result<FpStore, String> {
    match detect_format(path, requested_fmt) {
        InputFormat::Hex => {
            let f = File::open(path).map_err(|e| format!("failed to open '{path}': {e}"))?;
            let reader = BufReader::new(f);
            let mut store = FpStore::new(n_bits)?;
            for (lineno, line_res) in reader.lines().enumerate() {
                let line =
                    line_res.map_err(|e| format!("read error at line {}: {e}", lineno + 1))?;
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let mut parts = trimmed.split_whitespace();
                let first = parts.next().unwrap();
                let (id, hex) = if let Some(second) = parts.next() {
                    (first.to_string(), second)
                } else {
                    (format!("FP_{:06}", store.len()), first)
                };
                let (id, words) = FpStore::from_hex_str(id, hex, n_bits)?;
                store.push(id, &words);
            }
            Ok(store)
        }
        InputFormat::Smi | InputFormat::Auto => {
            let records = load_smiles_file(path)?;
            compute_morgan_store(&records, radius, n_bits, threads)
        }
    }
}

fn run_morgan(cfg: &CliArgs) -> Result<ExitCode, String> {
    let (dev_used, gpu_fallback) = resolve_device(cfg.device);
    let t0 = Instant::now();
    let records = if let Some(ref path) = cfg.input {
        load_smiles_file(path)?
    } else if let Some(n) = cfg.synthetic {
        generate_synthetic_smiles(n, cfg.seed)
    } else {
        return Err("morgan requires --input PATH or --synthetic N".to_string());
    };
    let store = compute_morgan_store(&records, cfg.radius, cfg.bits, cfg.threads)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut w = open_writer(&cfg.out)?;
    if cfg.summary {
        let mean_bits: f64 = if store.len() == 0 {
            0.0
        } else {
            store.popcounts.iter().map(|&p| p as f64).sum::<f64>() / store.len() as f64
        };
        if cfg.json {
            writeln!(
                w,
                "{{\"command\":\"morgan\",\"version\":\"{VERSION}\",\"device_requested\":\"{}\",\"device_used\":\"{dev_used}\",\"gpu_fallback\":{gpu_fallback},\"count\":{},\"bits\":{},\"radius\":{},\"threads\":{},\"mean_on_bits\":{mean_bits:.3},\"wall_ms\":{elapsed_ms:.3}}}",
                cfg.device.as_str(),
                store.len(),
                cfg.bits,
                cfg.radius,
                cfg.threads
            )
            .map_err(|e| e.to_string())?;
        } else {
            writeln!(
                w,
                "count={}\tbits={}\tradius={}\tthreads={}\tmean_on_bits={mean_bits:.3}\twall_ms={elapsed_ms:.3}\tdevice={dev_used}",
                store.len(),
                cfg.bits,
                cfg.radius,
                cfg.threads
            )
            .map_err(|e| e.to_string())?;
        }
    } else if cfg.json {
        writeln!(
            w,
            "{{\"command\":\"morgan\",\"version\":\"{VERSION}\",\"device_requested\":\"{}\",\"device_used\":\"{dev_used}\",\"gpu_fallback\":{gpu_fallback},\"bits\":{},\"radius\":{},\"threads\":{},\"wall_ms\":{elapsed_ms:.3},\"fingerprints\":[",
            cfg.device.as_str(),
            cfg.bits,
            cfg.radius,
            cfg.threads
        )
        .map_err(|e| e.to_string())?;
        for i in 0..store.len() {
            let comma = if i + 1 == store.len() { "" } else { "," };
            writeln!(
                w,
                "  {{\"id\":\"{}\",\"on_bits\":{},\"hex\":\"{}\"}}{comma}",
                store.ids[i],
                store.popcounts[i],
                store.row_to_hex(i)
            )
            .map_err(|e| e.to_string())?;
        }
        writeln!(w, "]}}").map_err(|e| e.to_string())?;
    } else {
        for i in 0..store.len() {
            writeln!(w, "{}\t{}", store.ids[i], store.row_to_hex(i)).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

fn load_pair_stores(cfg: &CliArgs) -> Result<(FpStore, Option<FpStore>, bool), String> {
    if let (Some(ref qp), Some(ref tp)) = (&cfg.query, &cfg.target) {
        let q = load_store(qp, cfg.input_format, cfg.bits, cfg.radius, cfg.threads)?;
        let t = load_store(tp, cfg.input_format, cfg.bits, cfg.radius, cfg.threads)?;
        Ok((q, Some(t), false))
    } else if let Some(ref ip) = cfg.input {
        let s = load_store(ip, cfg.input_format, cfg.bits, cfg.radius, cfg.threads)?;
        Ok((s, None, true))
    } else if let Some(n) = cfg.synthetic {
        let s = FpStore::synthetic(n, cfg.bits, cfg.seed)?;
        Ok((s, None, true))
    } else {
        Err("command requires --input PATH, --query/--target, or --synthetic N".to_string())
    }
}

fn run_tanimoto(cfg: &CliArgs) -> Result<ExitCode, String> {
    let (dev_used, gpu_fallback) = resolve_device(cfg.device);
    let (queries, target_opt, self_mode) = load_pair_stores(cfg)?;
    let targets = target_opt.as_ref().unwrap_or(&queries);

    let t0 = Instant::now();
    let mut w = open_writer(&cfg.out)?;
    if cfg.summary {
        let s = tanimoto_summary(
            &queries,
            targets,
            self_mode,
            cfg.include_self,
            cfg.threshold,
            cfg.threads,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mpairs_s = (s.pairs_evaluated as f64 / 1e6) / (elapsed_ms / 1000.0).max(1e-9);
        if cfg.json {
            writeln!(
                w,
                "{{\"command\":\"tanimoto\",\"version\":\"{VERSION}\",\"device_requested\":\"{}\",\"device_used\":\"{dev_used}\",\"gpu_fallback\":{gpu_fallback},\"hw_popcnt\":{},\"bits\":{},\"threads\":{},\"n_queries\":{},\"n_targets\":{},\"pairs\":{},\"hits\":{},\"threshold\":{},\"score_sum\":{:.6},\"max_score\":{:.6},\"checksum\":{},\"wall_ms\":{elapsed_ms:.3},\"mpairs_per_s\":{mpairs_s:.3}}}",
                cfg.device.as_str(),
                has_hw_popcnt(),
                cfg.bits,
                cfg.threads,
                s.n_queries,
                s.n_targets,
                s.pairs_evaluated,
                s.hits_above_threshold,
                cfg.threshold,
                s.score_sum,
                s.max_score,
                s.checksum
            )
            .map_err(|e| e.to_string())?;
        } else {
            writeln!(
                w,
                "n_queries={}\tn_targets={}\tpairs={}\thits={}\tmax_score={:.6}\tchecksum={}\twall_ms={elapsed_ms:.3}\tmpairs_per_s={mpairs_s:.3}\tthreads={}\thw_popcnt={}\tdevice={dev_used}",
                s.n_queries,
                s.n_targets,
                s.pairs_evaluated,
                s.hits_above_threshold,
                s.max_score,
                s.checksum,
                cfg.threads,
                has_hw_popcnt()
            )
            .map_err(|e| e.to_string())?;
        }
    } else {
        let pairs = tanimoto_pairs(
            &queries,
            targets,
            self_mode,
            cfg.include_self,
            cfg.threshold,
            cfg.threads,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if cfg.json {
            writeln!(
                w,
                "{{\"command\":\"tanimoto\",\"version\":\"{VERSION}\",\"device_requested\":\"{}\",\"device_used\":\"{dev_used}\",\"gpu_fallback\":{gpu_fallback},\"hw_popcnt\":{},\"bits\":{},\"threads\":{},\"threshold\":{},\"count\":{},\"wall_ms\":{elapsed_ms:.3},\"pairs\":[",
                cfg.device.as_str(),
                has_hw_popcnt(),
                cfg.bits,
                cfg.threads,
                cfg.threshold,
                pairs.len()
            )
            .map_err(|e| e.to_string())?;
            for (idx, p) in pairs.iter().enumerate() {
                let comma = if idx + 1 == pairs.len() { "" } else { "," };
                writeln!(
                    w,
                    "  {{\"i\":{},\"j\":{},\"q\":\"{}\",\"t\":\"{}\",\"score\":{:.6}}}{comma}",
                    p.i, p.j, queries.ids[p.i], targets.ids[p.j], p.score
                )
                .map_err(|e| e.to_string())?;
            }
            writeln!(w, "]}}").map_err(|e| e.to_string())?;
        } else {
            writeln!(w, "q_id\tt_id\ttanimoto").map_err(|e| e.to_string())?;
            for p in &pairs {
                writeln!(w, "{}\t{}\t{:.6}", queries.ids[p.i], targets.ids[p.j], p.score)
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

fn run_knn(cfg: &CliArgs) -> Result<ExitCode, String> {
    let (dev_used, gpu_fallback) = resolve_device(cfg.device);
    let (queries, target_opt, self_mode) = load_pair_stores(cfg)?;
    let targets = target_opt.as_ref().unwrap_or(&queries);

    let t0 = Instant::now();
    let rows = knn_search(
        &queries,
        targets,
        cfg.k,
        self_mode,
        cfg.include_self,
        cfg.threshold,
        cfg.threads,
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_pairs = queries.len() as u64 * targets.len() as u64;
    let mpairs_s = (total_pairs as f64 / 1e6) / (elapsed_ms / 1000.0).max(1e-9);

    let mut w = open_writer(&cfg.out)?;
    if cfg.summary {
        let mut checksum = 0u64;
        let mut total_hits = 0usize;
        for (i, row) in rows.iter().enumerate() {
            total_hits += row.len();
            for (rank, h) in row.iter().enumerate() {
                let q = (h.score * 1_000_000.0).round() as u64;
                checksum = checksum.wrapping_add(
                    q.wrapping_mul(((i as u64 + 1) * 1315423911) ^ (rank as u64 + 1))
                        ^ (h.idx as u64),
                );
            }
        }
        if cfg.json {
            writeln!(
                w,
                "{{\"command\":\"knn\",\"version\":\"{VERSION}\",\"device_requested\":\"{}\",\"device_used\":\"{dev_used}\",\"gpu_fallback\":{gpu_fallback},\"hw_popcnt\":{},\"bits\":{},\"k\":{},\"threads\":{},\"n_queries\":{},\"n_targets\":{},\"total_hits\":{},\"checksum\":{},\"wall_ms\":{elapsed_ms:.3},\"mpairs_per_s\":{mpairs_s:.3}}}",
                cfg.device.as_str(),
                has_hw_popcnt(),
                cfg.bits,
                cfg.k,
                cfg.threads,
                queries.len(),
                targets.len(),
                total_hits,
                checksum
            )
            .map_err(|e| e.to_string())?;
        } else {
            writeln!(
                w,
                "n_queries={}\tn_targets={}\tk={}\ttotal_hits={}\tchecksum={}\twall_ms={elapsed_ms:.3}\tmpairs_per_s={mpairs_s:.3}\tthreads={}\thw_popcnt={}\tdevice={dev_used}",
                queries.len(),
                targets.len(),
                cfg.k,
                total_hits,
                checksum,
                cfg.threads,
                has_hw_popcnt()
            )
            .map_err(|e| e.to_string())?;
        }
    } else if cfg.json {
        writeln!(
            w,
            "{{\"command\":\"knn\",\"version\":\"{VERSION}\",\"device_requested\":\"{}\",\"device_used\":\"{dev_used}\",\"gpu_fallback\":{gpu_fallback},\"hw_popcnt\":{},\"bits\":{},\"k\":{},\"threads\":{},\"wall_ms\":{elapsed_ms:.3},\"results\":[",
            cfg.device.as_str(),
            has_hw_popcnt(),
            cfg.bits,
            cfg.k,
            cfg.threads
        )
        .map_err(|e| e.to_string())?;
        for (i, row) in rows.iter().enumerate() {
            let comma = if i + 1 == rows.len() { "" } else { "," };
            write!(w, "  {{\"query\":\"{}\",\"neighbors\":[", queries.ids[i])
                .map_err(|e| e.to_string())?;
            for (r, h) in row.iter().enumerate() {
                let hc = if r + 1 == row.len() { "" } else { "," };
                write!(
                    w,
                    "{{\"idx\":{},\"id\":\"{}\",\"score\":{:.6}}}{hc}",
                    h.idx, targets.ids[h.idx], h.score
                )
                .map_err(|e| e.to_string())?;
            }
            writeln!(w, "]}}{comma}").map_err(|e| e.to_string())?;
        }
        writeln!(w, "]}}").map_err(|e| e.to_string())?;
    } else {
        writeln!(w, "q_id\trank\tt_id\tt_idx\ttanimoto").map_err(|e| e.to_string())?;
        for (i, row) in rows.iter().enumerate() {
            for (r, h) in row.iter().enumerate() {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{:.6}",
                    queries.ids[i],
                    r + 1,
                    targets.ids[h.idx],
                    h.idx,
                    h.score
                )
                .map_err(|e| e.to_string())?;
            }
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

fn run_smoke(cfg: &CliArgs) -> Result<ExitCode, String> {
    let (dev_used, gpu_fallback) = resolve_device(cfg.device);
    let pairs = [("CCO", "OCC"), ("CC(=O)O", "O=C(O)C"), ("c1ccccc1O", "Oc1ccccc1")];
    for (a, b) in pairs {
        let ma = parse_smiles(a)?;
        let mb = parse_smiles(b)?;
        let mut fa = vec![0u64; cfg.bits / 64];
        let mut fb = vec![0u64; cfg.bits / 64];
        morgan_fingerprint_words(&ma, cfg.radius, cfg.bits, &mut fa);
        morgan_fingerprint_words(&mb, cfg.radius, cfg.bits, &mut fb);
        if fa != fb {
            return Err(format!("morgan invariance mismatch for {a} vs {b}"));
        }
    }

    let n = cfg.synthetic.unwrap_or(128);
    let store = FpStore::synthetic(n, cfg.bits, cfg.seed)?;
    let ref_mat = tanimoto_matrix_ref(&store, true);
    let fast_mat = tanimoto_pairs(&store, &store, true, true, 0.0, cfg.threads);
    if ref_mat.len() != fast_mat.len() {
        return Err("tanimoto matrix length mismatch".to_string());
    }
    for (r, f) in ref_mat.iter().zip(fast_mat.iter()) {
        if r.i != f.i || r.j != f.j || r.score.to_bits() != f.score.to_bits() {
            return Err(format!("tanimoto mismatch at ({}, {})", r.i, r.j));
        }
    }

    let ref_knn = knn_search_ref(&store, cfg.k, false, 0.0);
    let fast_knn_1 = knn_search(&store, &store, cfg.k, true, false, 0.0, 1);
    let fast_knn_t = knn_search(&store, &store, cfg.k, true, false, 0.0, cfg.threads);
    if ref_knn != fast_knn_1 || fast_knn_1 != fast_knn_t {
        return Err("knn parity or determinism mismatch".to_string());
    }

    let mut w = open_writer(&cfg.out)?;
    if cfg.json {
        writeln!(
            w,
            "{{\"command\":\"smoke\",\"status\":\"ok\",\"version\":\"{VERSION}\",\"device_requested\":\"{}\",\"device_used\":\"{dev_used}\",\"gpu_fallback\":{gpu_fallback},\"hw_popcnt\":{},\"bits\":{},\"radius\":{},\"n\":{},\"k\":{},\"threads\":{}}}",
            cfg.device.as_str(),
            has_hw_popcnt(),
            cfg.bits,
            cfg.radius,
            n,
            cfg.k,
            cfg.threads
        )
        .map_err(|e| e.to_string())?;
    } else {
        writeln!(
            w,
            "smoke=ok\tbits={}\tradius={}\tn={}\tk={}\tthreads={}\thw_popcnt={}\tdevice={dev_used}",
            cfg.bits,
            cfg.radius,
            n,
            cfg.k,
            cfg.threads,
            has_hw_popcnt()
        )
        .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match parse_args(&args) {
        Ok(Some(c)) => c,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    let res = match cfg.command.as_str() {
        "morgan" => run_morgan(&cfg),
        "tanimoto" => run_tanimoto(&cfg),
        "knn" => run_knn(&cfg),
        "smoke" => run_smoke(&cfg),
        _ => unreachable!(),
    };

    match res {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}
