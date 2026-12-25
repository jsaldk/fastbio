mod adapter;
mod cache;
mod fasta;
mod manifest;
mod sha256;

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use adapter::run_member_batch;
use cache::{ContentCache, MatchHit};
use fasta::{chunk_indices, read_fasta, SequenceRecord};
use manifest::{json_escape, ReleaseManifest};

const VERSION: &str = "0.1.0";
const MAX_CPU_BUDGET: usize = 24;

fn parse_slurm_cpus(val: Option<&str>) -> Option<usize> {
    let s = val?.trim();
    if s.is_empty() {
        return None;
    }
    s.parse::<usize>().ok().filter(|&n| n > 0)
}

fn parse_cgroup_cpu_max(content: &str) -> Option<usize> {
    let mut parts = content.split_whitespace();
    let quota_str = parts.next()?;
    if quota_str == "max" {
        return None;
    }
    let period_str = parts.next()?;
    let quota = quota_str.parse::<u64>().ok()?;
    let period = period_str.parse::<u64>().ok()?;
    if quota == 0 || period == 0 {
        return None;
    }
    Some((quota.div_ceil(period) as usize).max(1))
}

fn parse_cgroup_v1_quota(quota_str: &str, period_str: &str) -> Option<usize> {
    let quota = quota_str.trim().parse::<i64>().ok()?;
    let period = period_str.trim().parse::<i64>().ok()?;
    if quota <= 0 || period <= 0 {
        return None;
    }
    Some(((quota as u64).div_ceil(period as u64) as usize).max(1))
}

fn detect_cgroup_cpus() -> Option<usize> {
    if let Ok(content) = fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        if let Some(n) = parse_cgroup_cpu_max(&content) {
            return Some(n);
        }
    }
    let quota = fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").ok()?;
    let period = fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us").ok()?;
    parse_cgroup_v1_quota(&quota, &period)
}

fn compute_cpu_budget(
    available_parallelism: Option<usize>,
    slurm_cpus: Option<usize>,
    cgroup_cpus: Option<usize>,
) -> usize {
    let mut budget = MAX_CPU_BUDGET;
    for limit in [available_parallelism, slurm_cpus, cgroup_cpus].into_iter().flatten() {
        if limit > 0 {
            budget = budget.min(limit);
        }
    }
    budget.max(1)
}

fn detect_cpu_budget() -> usize {
    let available = thread::available_parallelism().ok().map(|n| n.get());
    let slurm = parse_slurm_cpus(std::env::var("SLURM_CPUS_PER_TASK").ok().as_deref());
    let cgroup = detect_cgroup_cpus();
    compute_cpu_budget(available, slurm, cgroup)
}

fn plan_concurrency(requested_jobs: usize, requested_threads: usize, budget: usize) -> (usize, usize) {
    let budget = budget.max(1);
    let jobs = requested_jobs.max(1).min(budget);
    let max_threads_per_job = (budget / jobs).max(1);
    let threads = requested_threads.max(1).min(max_threads_per_job);
    (jobs, threads)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DevicePref {
    Cpu,
    Gpu,
    Auto,
}

impl DevicePref {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "invalid --device value '{other}' (expected cpu, gpu, or auto)"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Auto => "auto",
        }
    }
}

struct RunConfig {
    manifest_path: PathBuf,
    input_path: PathBuf,
    output_path: Option<PathBuf>,
    cache_dir: PathBuf,
    appl: Option<Vec<String>>,
    batch_size: usize,
    jobs: usize,
    threads: usize,
    device: DevicePref,
    resume: bool,
    dry_run: bool,
    stats_json: Option<PathBuf>,
    work_dir: Option<PathBuf>,
}

struct PendingBatch {
    member_idx: usize,
    batch_idx: usize,
    seq_indices: Vec<usize>,
    cache_keys: Vec<(String, String)>, // (seq_sha256, cache_key)
}

#[derive(Default)]
struct MemberStats {
    name: String,
    adapter: String,
    db_version: String,
    qualification: String,
    enabled: bool,
    cache_hits: usize,
    cache_misses: usize,
    unique_executed: usize,
    batches_run: usize,
    match_count: usize,
    elapsed_ms: u128,
    error: Option<String>,
}

struct OutputRow {
    seq_idx: usize,
    member_idx: usize,
    seq_id: String,
    seq_sha256: String,
    seq_len: usize,
    member_name: String,
    db_version: String,
    hit: MatchHit,
}

fn print_help() {
    println!(
        "interproscan-fast {VERSION}\n\
         Pure-CPU offline core runner, content-addressed cache, and member scheduler for InterProScan.\n\n\
         USAGE:\n\
           interproscan-fast run [OPTIONS]\n\
           interproscan-fast plan [OPTIONS]\n\
           interproscan-fast manifest init\n\
           interproscan-fast manifest show --manifest FILE [--format tsv|json]\n\
           interproscan-fast cache stats --cache-dir DIR\n\
           interproscan-fast cache clear --cache-dir DIR\n\n\
         OPTIONS (run / plan):\n\
           --manifest PATH       Local release manifest TSV (required)\n\
           -i, --input PATH      Input protein FASTA file (required)\n\
           -o, --output PATH     Output normalized TSV path (default: stdout)\n\
           --cache-dir PATH      Offline content-addressed cache directory\n\
           --appl LIST           Comma-separated member filter (default: enabled members)\n\
           --batch-size N        Max unique sequences per member batch (default: 500)\n\
           --jobs N              Max concurrent member batch workers (default: 1)\n\
           --threads N           Threads passed to member adapters (default: 1)\n\
           --device cpu|gpu|auto Requested device (CPU default; safe fallback to cpu)\n\
           --work-dir PATH       Directory for temporary batch files\n\
           --resume              Reuse completed cache entries (on by default)\n\
           --dry-run             Do not execute member binaries\n\
           --stats-json PATH     Write JSON run summary with per-member timings\n\
           -V, --version         Print version and exit\n\
           -h, --help            Print help and exit"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return ExitCode::from(2);
    }

    match args[0].as_str() {
        "-h" | "--help" => {
            print_help();
            ExitCode::SUCCESS
        }
        "-V" | "--version" => {
            println!("interproscan-fast {VERSION}");
            ExitCode::SUCCESS
        }
        "run" => match parse_run_config(&args[1..], false) {
            Ok(cfg) => match execute_run(&cfg) {
                Ok(has_err) => {
                    if has_err {
                        ExitCode::from(1)
                    } else {
                        ExitCode::SUCCESS
                    }
                }
                Err(e) => {
                    eprintln!("interproscan-fast: error: {e}");
                    ExitCode::from(2)
                }
            },
            Err(e) => {
                eprintln!("interproscan-fast: error: {e}");
                ExitCode::from(2)
            }
        },
        "plan" => match parse_run_config(&args[1..], true) {
            Ok(cfg) => match execute_run(&cfg) {
                Ok(_) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("interproscan-fast: error: {e}");
                    ExitCode::from(2)
                }
            },
            Err(e) => {
                eprintln!("interproscan-fast: error: {e}");
                ExitCode::from(2)
            }
        },
        "manifest" => cmd_manifest(&args[1..]),
        "cache" => cmd_cache(&args[1..]),
        other => {
            eprintln!("interproscan-fast: unknown command '{other}'");
            ExitCode::from(2)
        }
    }
}

fn cmd_manifest(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("interproscan-fast: manifest requires subcommand 'init' or 'show'");
        return ExitCode::from(2);
    }
    match args[0].as_str() {
        "init" => {
            print!("{}", ReleaseManifest::template());
            ExitCode::SUCCESS
        }
        "show" => {
            let mut manifest_path: Option<PathBuf> = None;
            let mut format = "json".to_string();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--manifest" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("interproscan-fast: missing value for --manifest");
                            return ExitCode::from(2);
                        }
                        manifest_path = Some(PathBuf::from(&args[i]));
                    }
                    "--format" => {
                        i += 1;
                        if i >= args.len() {
                            eprintln!("interproscan-fast: missing value for --format");
                            return ExitCode::from(2);
                        }
                        format = args[i].clone();
                    }
                    other => {
                        eprintln!("interproscan-fast: unknown flag '{other}'");
                        return ExitCode::from(2);
                    }
                }
                i += 1;
            }
            let Some(path) = manifest_path else {
                eprintln!("interproscan-fast: manifest show requires --manifest PATH");
                return ExitCode::from(2);
            };
            match ReleaseManifest::load(&path) {
                Ok(m) => {
                    if format == "json" {
                        print!("{}", m.to_json());
                    } else if format == "tsv" {
                        println!("interproscan_version\t{}", m.interproscan_version);
                        println!("install_root\t{}", m.install_root);
                        for mem in &m.members {
                            println!(
                                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                                mem.name,
                                mem.enabled,
                                mem.adapter.as_str(),
                                mem.db_version,
                                mem.db_path,
                                mem.exec_path,
                                mem.flags,
                                mem.max_batch,
                                mem.qualification
                            );
                        }
                    } else {
                        eprintln!("interproscan-fast: invalid --format '{format}'");
                        return ExitCode::from(2);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("interproscan-fast: error: {e}");
                    ExitCode::from(2)
                }
            }
        }
        other => {
            eprintln!("interproscan-fast: unknown manifest subcommand '{other}'");
            ExitCode::from(2)
        }
    }
}

fn cmd_cache(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("interproscan-fast: cache requires subcommand 'stats' or 'clear'");
        return ExitCode::from(2);
    }
    let sub = args[0].as_str();
    let mut cache_dir: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cache-dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("interproscan-fast: missing value for --cache-dir");
                    return ExitCode::from(2);
                }
                cache_dir = Some(PathBuf::from(&args[i]));
            }
            other => {
                eprintln!("interproscan-fast: unknown flag '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let Some(dir) = cache_dir else {
        eprintln!("interproscan-fast: cache {sub} requires --cache-dir DIR");
        return ExitCode::from(2);
    };
    let cache = ContentCache::new(dir);
    match sub {
        "stats" => match cache.stats() {
            Ok((count, bytes)) => {
                println!("{{\"entries\":{count},\"bytes\":{bytes}}}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("interproscan-fast: error: {e}");
                ExitCode::from(2)
            }
        },
        "clear" => match cache.clear() {
            Ok(removed) => {
                println!("{{\"removed_entries\":{removed}}}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("interproscan-fast: error: {e}");
                ExitCode::from(2)
            }
        },
        other => {
            eprintln!("interproscan-fast: unknown cache subcommand '{other}'");
            ExitCode::from(2)
        }
    }
}

fn parse_run_config(args: &[String], force_dry_run: bool) -> Result<RunConfig, String> {
    let mut manifest_path: Option<PathBuf> = None;
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut cache_dir = PathBuf::from(".interproscan_fast_cache");
    let mut appl: Option<Vec<String>> = None;
    let mut batch_size = 500usize;
    let mut jobs = 1usize;
    let mut threads = 1usize;
    let mut device = DevicePref::Cpu;
    let mut resume = true;
    let mut dry_run = force_dry_run;
    let mut stats_json: Option<PathBuf> = None;
    let mut work_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                manifest_path = Some(PathBuf::from(need_val(args, i, "--manifest")?));
            }
            "-i" | "--input" => {
                i += 1;
                input_path = Some(PathBuf::from(need_val(args, i, "--input")?));
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(need_val(args, i, "--output")?));
            }
            "--cache-dir" => {
                i += 1;
                cache_dir = PathBuf::from(need_val(args, i, "--cache-dir")?);
            }
            "--work-dir" => {
                i += 1;
                work_dir = Some(PathBuf::from(need_val(args, i, "--work-dir")?));
            }
            "--appl" => {
                i += 1;
                let list = need_val(args, i, "--appl")?
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                appl = Some(list);
            }
            "--batch-size" => {
                i += 1;
                batch_size = need_val(args, i, "--batch-size")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --batch-size".to_string())?
                    .max(1);
            }
            "--jobs" => {
                i += 1;
                jobs = need_val(args, i, "--jobs")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --jobs".to_string())?
                    .max(1);
            }
            "--threads" => {
                i += 1;
                threads = need_val(args, i, "--threads")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads".to_string())?
                    .max(1);
            }
            "--device" => {
                i += 1;
                device = DevicePref::parse(need_val(args, i, "--device")?)?;
            }
            "--resume" => resume = true,
            "--no-resume" => resume = false,
            "--dry-run" => dry_run = true,
            "--stats-json" => {
                i += 1;
                stats_json = Some(PathBuf::from(need_val(args, i, "--stats-json")?));
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let manifest_path = manifest_path.ok_or_else(|| "missing required --manifest PATH".to_string())?;
    let input_path = input_path.ok_or_else(|| "missing required -i/--input PATH".to_string())?;

    Ok(RunConfig {
        manifest_path,
        input_path,
        output_path,
        cache_dir,
        appl,
        batch_size,
        jobs,
        threads,
        device,
        resume,
        dry_run,
        stats_json,
        work_dir,
    })
}

fn need_val<'a>(args: &'a [String], idx: usize, flag: &str) -> Result<&'a str, String> {
    args.get(idx)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn execute_run(cfg: &RunConfig) -> Result<bool, String> {
    let t_total = Instant::now();
    let manifest = ReleaseManifest::load(&cfg.manifest_path)?;
    let members = manifest.filter_members(cfg.appl.as_deref())?;
    let seqs = read_fasta(&cfg.input_path)?;
    let cache = ContentCache::new(cfg.cache_dir.clone());

    let effective_device = match cfg.device {
        DevicePref::Cpu => "cpu",
        DevicePref::Gpu | DevicePref::Auto => {
            eprintln!(
                "interproscan-fast: device '{}' requested; core runner is pure-CPU, falling back to cpu",
                cfg.device.as_str()
            );
            "cpu"
        }
    };

    let work_dir = cfg
        .work_dir
        .clone()
        .unwrap_or_else(|| cfg.cache_dir.join("_work"));

    let mut member_stats: Vec<MemberStats> = members
        .iter()
        .map(|m| MemberStats {
            name: m.name.clone(),
            adapter: m.adapter.as_str().to_string(),
            db_version: m.db_version.clone(),
            qualification: m.qualification.clone(),
            enabled: m.enabled,
            ..MemberStats::default()
        })
        .collect();

    // Preserve first-seen batch order. Group once for all members so even a
    // warm cache needs just one key calculation and file read per unique input.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut by_digest = HashMap::with_capacity(seqs.len());
    for seq in &seqs {
        let group = *by_digest.entry(seq.sha256.as_str()).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[group].push(seq.index);
    }
    drop(by_digest);
    let mut rows: Vec<OutputRow> = Vec::new();
    let mut pending_batches: Vec<PendingBatch> = Vec::new();
    let mut seq_members_to_fill: Vec<Vec<(usize, String)>> = vec![Vec::new(); members.len()];

    for (m_idx, member) in members.iter().enumerate() {
        let mut miss_unique_indices: Vec<usize> = Vec::new();
        let mut miss_unique_keys: Vec<(String, String)> = Vec::new();

        for indices in &groups {
            let seq = &seqs[indices[0]];
            let key = ContentCache::key_for(
                &manifest.interproscan_version,
                &seq.sha256,
                &member.name,
                &member.db_version,
                &member.flags,
                member.adapter.as_str(),
            );
            if cfg.resume {
                if let Some(hits) = cache.get(&key) {
                    member_stats[m_idx].cache_hits += indices.len();
                    member_stats[m_idx].match_count += hits.len() * indices.len();
                    let mut emit = |index: usize, hit: MatchHit| {
                        let record = &seqs[index];
                        rows.push(OutputRow {
                            seq_idx: index,
                            member_idx: m_idx,
                            seq_id: record.id.clone(),
                            seq_sha256: record.sha256.clone(),
                            seq_len: record.seq.len(),
                            member_name: member.name.clone(),
                            db_version: member.db_version.clone(),
                            hit,
                        });
                    };
                    // Move the original hits for the first record. Only duplicate
                    // IDs need copies. The final row sort restores input order.
                    for &index in &indices[1..] {
                        for hit in &hits {
                            emit(index, hit.clone());
                        }
                    }
                    for hit in hits {
                        emit(indices[0], hit);
                    }
                    continue;
                }
            }
            member_stats[m_idx].cache_misses += indices.len();
            for &index in indices {
                seq_members_to_fill[m_idx].push((index, key.clone()));
            }
            miss_unique_indices.push(seq.index);
            miss_unique_keys.push((seq.sha256.clone(), key));
        }

        let effective_batch = cfg.batch_size.min(member.max_batch).max(1);
        for (b_idx, chunk) in chunk_indices(&miss_unique_indices, effective_batch)
            .into_iter()
            .enumerate()
        {
            let start = b_idx * effective_batch;
            let end = (start + chunk.len()).min(miss_unique_keys.len());
            pending_batches.push(PendingBatch {
                member_idx: m_idx,
                batch_idx: b_idx,
                seq_indices: chunk.to_vec(),
                cache_keys: miss_unique_keys[start..end].to_vec(),
            });
        }
    }

    let budget = detect_cpu_budget();
    let (planned_jobs, planned_threads) = plan_concurrency(cfg.jobs, cfg.threads, budget);

    let stats_mutex = Mutex::new(member_stats);
    let next_task = AtomicUsize::new(0);
    let n_workers = planned_jobs.min(pending_batches.len());
    let pid = std::process::id();
    let cache_hits_after: Mutex<BTreeMap<(usize, String), Vec<MatchHit>>> =
        Mutex::new(BTreeMap::new());

    thread::scope(|scope| {
        for _ in 0..n_workers {
            scope.spawn(|| loop {
                let idx = next_task.fetch_add(1, Ordering::Relaxed);
                if idx >= pending_batches.len() {
                    break;
                }
                let batch = &pending_batches[idx];
                let member = &members[batch.member_idx];
                let batch_seqs: Vec<&SequenceRecord> =
                    batch.seq_indices.iter().map(|&si| &seqs[si]).collect();
                let tag = format!("p{pid}_m{}_b{}", batch.member_idx, batch.batch_idx);
                let t0 = Instant::now();
                let res = run_member_batch(
                    member,
                    &manifest.install_root,
                    &batch_seqs,
                    planned_threads,
                    &work_dir,
                    &tag,
                    cfg.dry_run,
                );
                let dt_ms = t0.elapsed().as_millis();

                match res {
                    Ok(out) => {
                        let mut fresh = BTreeMap::new();
                        for (sha, key) in &batch.cache_keys {
                            let hits = out.hits_by_seq_sha.get(sha).cloned().unwrap_or_default();
                            if !cfg.dry_run {
                                if let Err(e) = cache.put(
                                    key,
                                    sha,
                                    &member.name,
                                    &member.db_version,
                                    &hits,
                                ) {
                                    let mut sg = stats_mutex.lock().unwrap();
                                    sg[batch.member_idx].error = Some(e);
                                }
                            }
                            fresh.insert((batch.member_idx, key.clone()), hits);
                        }
                        {
                            let mut ag = cache_hits_after.lock().unwrap();
                            ag.extend(fresh);
                        }
                        let mut sg = stats_mutex.lock().unwrap();
                        sg[batch.member_idx].elapsed_ms += dt_ms;
                        sg[batch.member_idx].batches_run += 1;
                        sg[batch.member_idx].unique_executed += batch.seq_indices.len();
                    }
                    Err(e) => {
                        let mut sg = stats_mutex.lock().unwrap();
                        sg[batch.member_idx].elapsed_ms += dt_ms;
                        sg[batch.member_idx].batches_run += 1;
                        sg[batch.member_idx].error = Some(e);
                    }
                }
            });
        }
    });

    if !cfg.dry_run {
        let _ = fs::remove_dir(&work_dir);
    }

    let mut member_stats = stats_mutex.into_inner().unwrap();
    let fresh_map = cache_hits_after.into_inner().unwrap();
    drop(groups);

    for (m_idx, entries) in seq_members_to_fill.iter().enumerate() {
        let member = &members[m_idx];
        for (seq_idx, key) in entries {
            if let Some(hits) = fresh_map.get(&(m_idx, key.clone())) {
                let seq = &seqs[*seq_idx];
                member_stats[m_idx].match_count += hits.len();
                for hit in hits {
                    rows.push(OutputRow {
                        seq_idx: seq.index,
                        member_idx: m_idx,
                        seq_id: seq.id.clone(),
                        seq_sha256: seq.sha256.clone(),
                        seq_len: seq.seq.len(),
                        member_name: member.name.clone(),
                        db_version: member.db_version.clone(),
                        hit: hit.clone(),
                    });
                }
            }
        }
    }

    // Strictly deterministic output order regardless of scheduler completion order.
    rows.sort_by(|a, b| {
        (
            a.seq_idx,
            a.member_idx,
            &a.hit.signature,
            a.hit.start,
            a.hit.end,
        )
            .cmp(&(
                b.seq_idx,
                b.member_idx,
                &b.hit.signature,
                b.hit.start,
                b.hit.end,
            ))
    });

    write_output(cfg.output_path.as_deref(), &rows)?;

    let total_ms = t_total.elapsed().as_millis();
    let has_error = member_stats.iter().any(|s| s.error.is_some());

    if let Some(stats_path) = &cfg.stats_json {
        write_stats_json(
            stats_path,
            &manifest,
            cfg,
            planned_jobs,
            planned_threads,
            effective_device,
            seqs.len(),
            rows.len(),
            total_ms,
            &member_stats,
        )?;
    }

    if cfg.dry_run && cfg.stats_json.is_none() {
        for s in &member_stats {
            eprintln!(
                "plan: member={} adapter={} db={} qual={} cache_hits={} cache_misses={} unique_pending={}",
                s.name, s.adapter, s.db_version, s.qualification, s.cache_hits, s.cache_misses, s.unique_executed
            );
        }
    } else if cfg.stats_json.is_none() {
        for s in &member_stats {
            if let Some(err) = &s.error {
                eprintln!("interproscan-fast: member {} failed: {err}", s.name);
            }
        }
    }

    Ok(has_error)
}

fn write_output(path: Option<&Path>, rows: &[OutputRow]) -> Result<(), String> {
    let header = "seq_id\tseq_sha256\tseq_len\tmember\tdb_version\tsignature\tdescription\tevalue\tscore\tstart\tend\tadapter\n";
    match path {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!("failed to create output dir '{}': {e}", parent.display())
                    })?;
                }
            }
            let f = File::create(p)
                .map_err(|e| format!("failed to create output '{}': {e}", p.display()))?;
            let mut w = BufWriter::new(f);
            w.write_all(header.as_bytes())
                .map_err(|e| format!("output write error: {e}"))?;
            for r in rows {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    r.seq_id,
                    r.seq_sha256,
                    r.seq_len,
                    r.member_name,
                    r.db_version,
                    r.hit.signature,
                    r.hit.description,
                    r.hit.evalue,
                    r.hit.score,
                    r.hit.start,
                    r.hit.end,
                    r.hit.adapter
                )
                .map_err(|e| format!("output write error: {e}"))?;
            }
            w.flush().map_err(|e| format!("output flush error: {e}"))
        }
        None => {
            let stdout = io::stdout();
            let mut w = BufWriter::new(stdout.lock());
            w.write_all(header.as_bytes())
                .map_err(|e| format!("stdout write error: {e}"))?;
            for r in rows {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    r.seq_id,
                    r.seq_sha256,
                    r.seq_len,
                    r.member_name,
                    r.db_version,
                    r.hit.signature,
                    r.hit.description,
                    r.hit.evalue,
                    r.hit.score,
                    r.hit.start,
                    r.hit.end,
                    r.hit.adapter
                )
                .map_err(|e| format!("stdout write error: {e}"))?;
            }
            w.flush().map_err(|e| format!("stdout flush error: {e}"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_stats_json(
    path: &Path,
    manifest: &ReleaseManifest,
    cfg: &RunConfig,
    planned_jobs: usize,
    planned_threads: usize,
    effective_device: &str,
    sequences: usize,
    total_rows: usize,
    total_ms: u128,
    member_stats: &[MemberStats],
) -> Result<(), String> {
    let mut s = String::from("{\n");
    s.push_str(&format!("  \"version\": \"{VERSION}\",\n"));
    s.push_str(&format!(
        "  \"interproscan_version\": \"{}\",\n",
        json_escape(&manifest.interproscan_version)
    ));
    s.push_str(&format!(
        "  \"requested_device\": \"{}\",\n",
        cfg.device.as_str()
    ));
    s.push_str(&format!("  \"effective_device\": \"{effective_device}\",\n"));
    s.push_str(&format!("  \"dry_run\": {},\n", cfg.dry_run));
    s.push_str(&format!("  \"jobs\": {planned_jobs},\n"));
    s.push_str(&format!("  \"threads\": {planned_threads},\n"));
    s.push_str(&format!("  \"batch_size\": {},\n", cfg.batch_size));
    s.push_str(&format!("  \"sequences\": {sequences},\n"));
    s.push_str(&format!("  \"total_matches\": {total_rows},\n"));
    s.push_str(&format!("  \"total_elapsed_ms\": {total_ms},\n"));
    s.push_str("  \"members\": [\n");
    for (i, m) in member_stats.iter().enumerate() {
        let comma = if i + 1 == member_stats.len() { "" } else { "," };
        let err_json = match &m.error {
            Some(e) => format!("\"{}\"", json_escape(e)),
            None => "null".to_string(),
        };
        s.push_str(&format!(
            "    {{\"name\":\"{}\",\"adapter\":\"{}\",\"db_version\":\"{}\",\"qualification\":\"{}\",\"enabled\":{},\"cache_hits\":{},\"cache_misses\":{},\"unique_executed\":{},\"batches_run\":{},\"match_count\":{},\"elapsed_ms\":{},\"error\":{err_json}}}{comma}\n",
            json_escape(&m.name),
            json_escape(&m.adapter),
            json_escape(&m.db_version),
            json_escape(&m.qualification),
            m.enabled,
            m.cache_hits,
            m.cache_misses,
            m.unique_executed,
            m.batches_run,
            m.match_count,
            m.elapsed_ms,
        ));
    }
    s.push_str("  ]\n}\n");
    fs::write(path, s)
        .map_err(|e| format!("failed to write stats JSON '{}': {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn offline_cache_cold_then_warm_and_deterministic_order() {
        let base = std::env::temp_dir().join(format!(
            "interproscan_fast_e2e_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let script = base.join("fake_hmmsearch.sh");
        fs::write(
            &script,
            "#!/bin/sh\n\
             OUT=\"\"\n\
             PREV=\"\"\n\
             for a in \"$@\"; do\n\
               if [ \"$PREV\" = \"--domtblout\" ]; then OUT=\"$a\"; fi\n\
               PREV=\"$a\"\n\
             done\n\
             FASTA=\"$PREV\"\n\
             : > \"$OUT\"\n\
             while IFS= read -r line; do\n\
               case \"$line\" in\n\
                 \\>*) ID=${line#>}; echo \"$ID - 120 FakeDom PF99999.1 100 1e-20 80.0 0.0 1 1 1e-21 1e-20 79.5 0.0 1 100 5 105 5 105 0.99 Fake domain\" >> \"$OUT\" ;;\n\
               esac\n\
             done < \"$FASTA\"\n",
        )
        .unwrap();
        let mut perms = fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).unwrap();

        let fasta = base.join("input.fa");
        fs::write(
            &fasta,
            ">s1\nMKKLLAAA\n>s2\nGGGGTTTT\n>s1_dup\nMKKLLAAA\n",
        )
        .unwrap();

        let manifest = base.join("manifest.tsv");
        fs::write(
            &manifest,
            format!(
                "interproscan_version\t5.48-83.0\n\
                 install_root\t{}\n\
                 Pfam\ttrue\thmmer-fast-hmmsearch\t33.1\tdummy.hmm\t{}\t--cut_ga\t2\tadapter-ready\n",
                base.display(),
                script.display()
            ),
        )
        .unwrap();

        let cache_dir = base.join("cache");
        let out_cold = base.join("cold.tsv");
        let stats_cold = base.join("cold.json");
        let cfg_cold = RunConfig {
            manifest_path: manifest.clone(),
            input_path: fasta.clone(),
            output_path: Some(out_cold.clone()),
            cache_dir: cache_dir.clone(),
            appl: None,
            batch_size: 2,
            jobs: 2,
            threads: 1,
            device: DevicePref::Cpu,
            resume: true,
            dry_run: false,
            stats_json: Some(stats_cold.clone()),
            work_dir: Some(base.join("work")),
        };
        assert!(!execute_run(&cfg_cold).unwrap());
        let cold_tsv = fs::read_to_string(&out_cold).unwrap();
        let cold_lines: Vec<&str> = cold_tsv.lines().collect();
        assert_eq!(cold_lines.len(), 4); // header + 3 rows
        assert!(cold_lines[1].starts_with("s1\t"));
        assert!(cold_lines[2].starts_with("s2\t"));
        assert!(cold_lines[3].starts_with("s1_dup\t"));

        // Second run must be 100% cache hits and byte-identical even if fake script is removed.
        fs::remove_file(&script).unwrap();
        let out_warm = base.join("warm.tsv");
        let stats_warm = base.join("warm.json");
        let cfg_warm = RunConfig {
            output_path: Some(out_warm.clone()),
            stats_json: Some(stats_warm.clone()),
            ..cfg_cold
        };
        assert!(!execute_run(&cfg_warm).unwrap());
        let warm_tsv = fs::read_to_string(&out_warm).unwrap();
        assert_eq!(cold_tsv, warm_tsv);
        let warm_stats = fs::read_to_string(&stats_warm).unwrap();
        assert!(warm_stats.contains("\"cache_hits\":3"));
        assert!(warm_stats.contains("\"cache_misses\":0"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn member_spec_passthrough_env_failure_reports_error() {
        let m = manifest::MemberSpec {
            name: "TMHMM".to_string(),
            enabled: true,
            adapter: manifest::AdapterKind::Passthrough,
            db_version: "2.0c".to_string(),
            db_path: "missing.model".to_string(),
            exec_path: "/nonexistent/decodeanhmm".to_string(),
            flags: String::new(),
            max_batch: 10,
            qualification: "missing-licensed-binary".to_string(),
        };
        let err = run_member_batch(
            &m,
            "",
            &[],
            1,
            &std::env::temp_dir().join("ipr_test_missing"),
            "t1",
            false,
        )
        .err()
        .unwrap();
        assert!(err.contains("failed to spawn"));
    }

    #[test]
    fn cache_invalidates_on_db_version_and_query_change() {
        let base = std::env::temp_dir().join(format!(
            "interproscan_fast_invalidation_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let script = base.join("fake_hmmsearch.sh");
        let write_fake = |sig: &str| {
            fs::write(
                &script,
                format!(
                    "#!/bin/sh\n\
                     OUT=\"\"\n\
                     PREV=\"\"\n\
                     for a in \"$@\"; do\n\
                       if [ \"$PREV\" = \"--domtblout\" ]; then OUT=\"$a\"; fi\n\
                       PREV=\"$a\"\n\
                     done\n\
                     FASTA=\"$PREV\"\n\
                     : > \"$OUT\"\n\
                     while IFS= read -r line; do\n\
                       case \"$line\" in\n\
                         \\>*) ID=${{line#>}}; echo \"$ID - 120 FakeDom {sig} 100 1e-20 80.0 0.0 1 1 1e-21 1e-20 79.5 0.0 1 100 5 105 5 105 0.99 Fake domain\" >> \"$OUT\" ;;\n\
                       esac\n\
                     done < \"$FASTA\"\n"
                ),
            )
            .unwrap();
            let mut perms = fs::metadata(&script).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&script, perms).unwrap();
        };

        let write_manifest = |path: &Path, db_ver: &str| {
            fs::write(
                path,
                format!(
                    "interproscan_version\t5.48-83.0\n\
                     install_root\t{}\n\
                     Pfam\ttrue\thmmer-fast-hmmsearch\t{db_ver}\tdummy.hmm\t{}\t--cut_ga\t2\tadapter-ready\n",
                    base.display(),
                    script.display()
                ),
            )
            .unwrap();
        };

        let fasta = base.join("input.fa");
        fs::write(&fasta, ">s1\nMKKLLAAA\n").unwrap();
        let manifest_v1 = base.join("manifest_v1.tsv");
        write_manifest(&manifest_v1, "33.1");
        write_fake("PF00001.1");

        let cache_dir = base.join("cache");
        let run_case = |label: &str, manifest: &Path, input: &Path| -> (String, String) {
            let out = base.join(format!("{label}.tsv"));
            let stats = base.join(format!("{label}.json"));
            let cfg = RunConfig {
                manifest_path: manifest.to_path_buf(),
                input_path: input.to_path_buf(),
                output_path: Some(out.clone()),
                cache_dir: cache_dir.clone(),
                appl: None,
                batch_size: 2,
                jobs: 1,
                threads: 1,
                device: DevicePref::Cpu,
                resume: true,
                dry_run: false,
                stats_json: Some(stats.clone()),
                work_dir: Some(base.join("work")),
            };
            assert!(!execute_run(&cfg).unwrap());
            (
                fs::read_to_string(&out).unwrap(),
                fs::read_to_string(&stats).unwrap(),
            )
        };

        // 1. Cold populate under db_version 33.1.
        let (tsv1, stats1) = run_case("cold_v1", &manifest_v1, &fasta);
        assert!(tsv1.contains("PF00001.1"));
        assert!(stats1.contains("\"cache_hits\":0"));
        assert!(stats1.contains("\"cache_misses\":1"));

        // 2. Replace script output; same db_version + same query must still hit cache.
        write_fake("PF00002.2");
        let (tsv_warm, stats_warm) = run_case("warm_v1", &manifest_v1, &fasta);
        assert_eq!(tsv_warm, tsv1);
        assert!(stats_warm.contains("\"cache_hits\":1"));
        assert!(stats_warm.contains("\"cache_misses\":0"));

        // Keep the member version fixed while changing the workflow release.
        let manifest_v6 = base.join("manifest_v6.tsv");
        let text = fs::read_to_string(&manifest_v1).unwrap();
        assert!(text.contains("5.48-83.0"));
        fs::write(&manifest_v6, text.replace("5.48-83.0", "6.0.3.0")).unwrap();
        let (tsv6, stats6) = run_case("cold_v6", &manifest_v6, &fasta);
        assert!(tsv6.contains("PF00002.2"));
        assert!(stats6.contains("\"cache_hits\":0"));
        let (again, _) = run_case("warm_v5_again", &manifest_v1, &fasta);
        assert_eq!(again, tsv1);

        // 3. Bump db_version to 33.2: must miss cache and return new signature.
        let manifest_v2 = base.join("manifest_v2.tsv");
        write_manifest(&manifest_v2, "33.2");
        let (tsv_v2, stats_v2) = run_case("cold_v2", &manifest_v2, &fasta);
        assert!(tsv_v2.contains("PF00002.2"));
        assert!(!tsv_v2.contains("PF00001.1"));
        assert!(stats_v2.contains("\"cache_hits\":0"));
        assert!(stats_v2.contains("\"cache_misses\":1"));

        // 4. Mutate query sequence bytes under same header and db_version 33.1: must miss cache.
        let fasta_mut = base.join("input_mut.fa");
        fs::write(&fasta_mut, ">s1\nMKKLLAAW\n").unwrap();
        let (tsv_mut, stats_mut) = run_case("cold_mut", &manifest_v1, &fasta_mut);
        assert!(tsv_mut.contains("PF00002.2"));
        assert!(!tsv_mut.contains("PF00001.1"));
        assert!(stats_mut.contains("\"cache_hits\":0"));
        assert!(stats_mut.contains("\"cache_misses\":1"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn budget_splits_threads_across_jobs_and_honors_lower_limits() {
        assert_eq!(plan_concurrency(2, 8, 8), (2, 4));
        assert_eq!(plan_concurrency(2, 24, 8), (2, 4));
        assert_eq!(plan_concurrency(4, 8, 24), (4, 6));
        assert_eq!(plan_concurrency(32, 4, 24), (24, 1));
        assert_eq!(plan_concurrency(2, 2, 24), (2, 2));
        assert_eq!(plan_concurrency(1, 1, 24), (1, 1));
        assert_eq!(plan_concurrency(3, 10, 8), (3, 2));
    }

    #[test]
    fn budget_parses_slurm_and_cgroup_limits() {
        assert_eq!(compute_cpu_budget(Some(64), None, None), 24);
        assert_eq!(compute_cpu_budget(Some(16), Some(8), Some(12)), 8);
        assert_eq!(compute_cpu_budget(Some(64), Some(32), Some(6)), 6);
        assert_eq!(compute_cpu_budget(None, None, None), 24);

        assert_eq!(parse_slurm_cpus(Some("8")), Some(8));
        assert_eq!(parse_slurm_cpus(Some(" 12 \n")), Some(12));
        assert_eq!(parse_slurm_cpus(Some("0")), None);
        assert_eq!(parse_slurm_cpus(Some("bad")), None);
        assert_eq!(parse_slurm_cpus(None), None);

        assert_eq!(parse_cgroup_cpu_max("800000 100000\n"), Some(8));
        assert_eq!(parse_cgroup_cpu_max("250000 100000\n"), Some(3));
        assert_eq!(parse_cgroup_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cgroup_cpu_max("0 100000\n"), None);

        assert_eq!(parse_cgroup_v1_quota("400000\n", "100000\n"), Some(4));
        assert_eq!(parse_cgroup_v1_quota("-1\n", "100000\n"), None);
        assert_eq!(parse_cgroup_v1_quota("100000\n", "0\n"), None);
    }
}
