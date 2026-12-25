use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::Instant;

use orthofinder_fast::adapters::{
    check_mcl_fast_graph_guard, probe_all, resolve_device, BackendKind, BackendOverrides,
    BackendProbe, DeviceRequest, Stage,
};
use orthofinder_fast::checkpoint::CheckpointStore;
use orthofinder_fast::fasta::{ingest_proteomes, resolve_seq_id, write_id_maps, ProteomeIndex};
use orthofinder_fast::mcl::{cluster_mcl, MclParams};
use orthofinder_fast::normalize::{
    build_normalized_graph, builtin_kmer_search, parse_outfmt6_hits, write_abc_graph, NormParams,
};
use orthofinder_fast::orthogroups::{write_manifest, write_orthogroups, ManifestContext, StageTiming};
use orthofinder_fast::sha256::sha256_hex;
use orthofinder_fast::synthetic::generate_synthetic_dataset;

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug)]
struct CliConfig {
    proteomes_dir: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    blast_hits: Option<PathBuf>,
    threads: usize,
    inflation: f64,
    evalue_max: f64,
    search_tool: String,
    msa_tool: String,
    tree_tool: String,
    stop_after_graph: bool,
    device: DeviceRequest,
    resume: bool,
    builtin_mcl: bool,
    allow_unqualified_backends: bool,
    dry_run: bool,
    info: bool,
    overrides: BackendOverrides,
    synthetic_out: Option<PathBuf>,
    synthetic_species: usize,
    synthetic_families: usize,
    synthetic_seed: u64,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            proteomes_dir: None,
            output_dir: None,
            blast_hits: None,
            threads: 1,
            inflation: 1.5,
            evalue_max: 1e-3,
            search_tool: "diamond".to_string(),
            msa_tool: "mafft".to_string(),
            tree_tool: "fasttree".to_string(),
            stop_after_graph: false,
            device: DeviceRequest::Cpu,
            resume: true,
            builtin_mcl: false,
            allow_unqualified_backends: false,
            dry_run: false,
            info: false,
            overrides: BackendOverrides::default(),
            synthetic_out: None,
            synthetic_species: 8,
            synthetic_families: 60,
            synthetic_seed: 42,
        }
    }
}

fn print_usage() {
    eprintln!(
        "orthofinder-fast {VERSION} — Native Rust OrthoFinder orchestrator & RBH/graph engine

USAGE:
  orthofinder-fast -f <proteomes_dir> -o <output_dir> [OPTIONS]
  orthofinder-fast --info
  orthofinder-fast --synthetic-gen <dir> [--species N] [--families M] [--seed S]

OPTIONS:
  -f <dir>                      Input directory containing FASTA proteomes
  -o <dir>                      Output directory (OrthoFinder layout)
  -t <N>                        Worker threads for search & normalization (default: 1)
  -I <float>                    MCL inflation parameter (default: 1.5)
  -e <float>                    Max E-value filter for BLAST/DIAMOND hits (default: 1e-3)
  -S <tool>                     Search backend: diamond | builtin (default: diamond)
  -A <tool>                     MSA backend for qualification: mafft | muscle | famsa
  -T <tool>                     Tree backend for qualification: fasttree | iqtree
  -og                           Stop after orthogroup inference (default stage set)
  --blast-hits <file>           Use precomputed all-vs-all outfmt-6 hit file
  --device <cpu|gpu|auto>       Compute device request (CPU-only; honest fallback)
  --search-bin <path>           Override search binary path
  --mcl-bin <path>              Override MCL binary path
  --msa-bin <path>              Override MSA binary path
  --tree-bin <path>             Override tree binary path
  --builtin-mcl                 Force built-in pure-Rust sparse MCL clustering
  --allow-unqualified-backends  Allow FastBio drop-ins past qualification guards
  --resume / --no-resume        Enable/disable content-addressed stage checkpoints
  --dry-run                     Validate inputs, probe backends, and print plan only
  --info                        Print detected backends, qualification, and device info
  --version                     Print version
  -h, --help                    Print this help"
    );
}

fn parse_args() -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;

    let need_val = |args: &[String], idx: &mut usize, flag: &str| -> Result<String, String> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| format!("missing value for {flag}"))
    };

    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "--version" | "-V" => {
                println!("orthofinder-fast {VERSION}");
                process::exit(0);
            }
            "--info" => cfg.info = true,
            "--dry-run" => cfg.dry_run = true,
            "--resume" => cfg.resume = true,
            "--no-resume" => cfg.resume = false,
            "--builtin-mcl" => cfg.builtin_mcl = true,
            "--allow-unqualified-backends" => cfg.allow_unqualified_backends = true,
            "-og" | "-op" | "-os" => cfg.stop_after_graph = true,
            "-f" => cfg.proteomes_dir = Some(PathBuf::from(need_val(&args, &mut i, "-f")?)),
            "-o" => cfg.output_dir = Some(PathBuf::from(need_val(&args, &mut i, "-o")?)),
            "-t" | "-a" => {
                let v = need_val(&args, &mut i, a)?;
                cfg.threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count '{v}'"))?
                    .max(1);
            }
            "-I" => {
                let v = need_val(&args, &mut i, "-I")?;
                let val = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid inflation '{v}'"))?;
                if !val.is_finite() || val < 1.0 {
                    return Err(format!("inflation must be >= 1.0, got {val}"));
                }
                cfg.inflation = val;
            }
            "-e" => {
                let v = need_val(&args, &mut i, "-e")?;
                let val = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid e-value '{v}'"))?;
                if !val.is_finite() || val < 0.0 {
                    return Err(format!("e-value must be >= 0.0, got {val}"));
                }
                cfg.evalue_max = val;
            }
            "-S" => cfg.search_tool = need_val(&args, &mut i, "-S")?,
            "-A" => cfg.msa_tool = need_val(&args, &mut i, "-A")?,
            "-T" => cfg.tree_tool = need_val(&args, &mut i, "-T")?,
            "--blast-hits" => {
                cfg.blast_hits = Some(PathBuf::from(need_val(&args, &mut i, "--blast-hits")?))
            }
            "--device" => {
                let v = need_val(&args, &mut i, "--device")?;
                cfg.device = DeviceRequest::parse(&v)?;
            }
            "--search-bin" => {
                cfg.overrides.search_bin =
                    Some(PathBuf::from(need_val(&args, &mut i, "--search-bin")?))
            }
            "--mcl-bin" => {
                cfg.overrides.mcl_bin = Some(PathBuf::from(need_val(&args, &mut i, "--mcl-bin")?))
            }
            "--msa-bin" => {
                cfg.overrides.msa_bin = Some(PathBuf::from(need_val(&args, &mut i, "--msa-bin")?))
            }
            "--tree-bin" => {
                cfg.overrides.tree_bin = Some(PathBuf::from(need_val(&args, &mut i, "--tree-bin")?))
            }
            "--synthetic-gen" => {
                cfg.synthetic_out = Some(PathBuf::from(need_val(&args, &mut i, "--synthetic-gen")?))
            }
            "--species" => {
                let v = need_val(&args, &mut i, "--species")?;
                cfg.synthetic_species = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid species count '{v}'"))?
                    .max(2);
            }
            "--families" => {
                let v = need_val(&args, &mut i, "--families")?;
                cfg.synthetic_families = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid family count '{v}'"))?
                    .max(1);
            }
            "--seed" => {
                let v = need_val(&args, &mut i, "--seed")?;
                cfg.synthetic_seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid seed '{v}'"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    Ok(cfg)
}

fn print_info(cfg: &CliConfig) {
    let device = resolve_device(cfg.device);
    let probes = probe_all(
        &cfg.search_tool,
        &cfg.msa_tool,
        &cfg.tree_tool,
        &cfg.overrides,
        cfg.allow_unqualified_backends,
    );
    println!("orthofinder-fast {VERSION}");
    println!(
        "device: requested={} selected={}{}",
        device.requested.as_str(),
        device.selected,
        device
            .fallback_reason
            .as_deref()
            .map(|r| format!(" ({r})"))
            .unwrap_or_default()
    );
    for p in &probes {
        println!(
            "backend.{}: name={} kind={} qualified={} version={}{}",
            p.stage.as_str(),
            p.name,
            p.kind.as_str(),
            p.qualified,
            p.version.as_deref().unwrap_or("none"),
            p.notes
                .as_deref()
                .map(|n| format!(" [{n}]"))
                .unwrap_or_default()
        );
    }
}

fn run_diamond_all_vs_all(
    diamond_bin: &Path,
    index: &ProteomeIndex,
    working_dir: &Path,
    threads: usize,
    evalue_max: f64,
    out_hits: &Path,
) -> Result<(), String> {
    let concat_fa = working_dir.join("all_proteomes.faa");
    let db_prefix = working_dir.join("all_proteomes");
    {
        let mut out = io::BufWriter::new(
            fs::File::create(&concat_fa).map_err(|e| format!("create concat fasta: {e}"))?,
        );
        let mut seq_iter = index.sequences.iter();
        for sp in &index.species {
            let file =
                fs::File::open(&sp.path).map_err(|e| format!("open {}: {e}", sp.path.display()))?;
            let reader = BufReader::new(file);
            for line in reader.lines() {
                let line = line.map_err(|e| format!("read {}: {e}", sp.path.display()))?;
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                if t.starts_with('>') {
                    if let Some(rec) = seq_iter.next() {
                        writeln!(out, ">{}", rec.ortho_id)
                            .map_err(|e| format!("write concat fasta: {e}"))?;
                    }
                } else {
                    writeln!(out, "{t}").map_err(|e| format!("write concat fasta: {e}"))?;
                }
            }
        }
        out.flush().map_err(|e| format!("flush concat fasta: {e}"))?;
    }

    let status = Command::new(diamond_bin)
        .args([
            "makedb",
            "--in",
            concat_fa.to_str().ok_or("non-utf8 path")?,
            "-d",
            db_prefix.to_str().ok_or("non-utf8 path")?,
            "--quiet",
        ])
        .status()
        .map_err(|e| format!("failed to run {} makedb: {e}", diamond_bin.display()))?;
    if !status.success() {
        return Err(format!("diamond makedb exited with {status}"));
    }

    let status = Command::new(diamond_bin)
        .args([
            "blastp",
            "-d",
            db_prefix.to_str().ok_or("non-utf8 path")?,
            "-q",
            concat_fa.to_str().ok_or("non-utf8 path")?,
            "-o",
            out_hits.to_str().ok_or("non-utf8 path")?,
            "--outfmt",
            "6",
            "-e",
            &format!("{evalue_max:.3e}"),
            "-p",
            &threads.to_string(),
            "--quiet",
        ])
        .status()
        .map_err(|e| format!("failed to run {} blastp: {e}", diamond_bin.display()))?;
    if !status.success() {
        return Err(format!("diamond blastp exited with {status}"));
    }
    Ok(())
}

fn run_external_mcl(
    mcl_bin: &Path,
    abc_path: &Path,
    out_clusters: &Path,
    inflation: f64,
    threads: usize,
) -> Result<(), String> {
    let status = Command::new(mcl_bin)
        .args([
            abc_path.to_str().ok_or("non-utf8 path")?,
            "--abc",
            "-I",
            &format!("{inflation:.4}"),
            "-te",
            &threads.to_string(),
            "-o",
            out_clusters.to_str().ok_or("non-utf8 path")?,
        ])
        .status()
        .map_err(|e| format!("failed to run {}: {e}", mcl_bin.display()))?;
    if !status.success() {
        return Err(format!("{} exited with {status}", mcl_bin.display()));
    }
    Ok(())
}

fn parse_mcl_clusters(path: &Path, index: &ProteomeIndex) -> Result<Vec<Vec<u32>>, String> {
    let file = fs::File::open(path).map_err(|e| format!("open clusters {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut seen = vec![false; index.sequences.len()];
    let mut clusters = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read clusters: {e}"))?;
        let mut group = Vec::new();
        for tok in line.split_whitespace() {
            if let Some(gid) = resolve_seq_id(index, tok) {
                if !seen[gid as usize] {
                    seen[gid as usize] = true;
                    group.push(gid);
                }
            }
        }
        if !group.is_empty() {
            group.sort_unstable();
            clusters.push(group);
        }
    }
    // Any node absent from the MCL graph is a singleton (unassigned gene).
    for (gid, was_seen) in seen.into_iter().enumerate() {
        if !was_seen {
            clusters.push(vec![gid as u32]);
        }
    }
    clusters.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    Ok(clusters)
}

fn write_clusters_file(
    clusters: &[Vec<u32>],
    index: &ProteomeIndex,
    path: &Path,
) -> io::Result<()> {
    let mut w = io::BufWriter::new(fs::File::create(path)?);
    for c in clusters {
        let mut first = true;
        for &gid in c {
            if !first {
                write!(w, "\t")?;
            }
            write!(w, "{}", index.sequences[gid as usize].ortho_id)?;
            first = false;
        }
        writeln!(w)?;
    }
    w.flush()
}

fn find_probe(probes: &[BackendProbe], stage: Stage) -> &BackendProbe {
    probes
        .iter()
        .find(|p| p.stage == stage)
        .expect("probe exists for stage")
}

fn run_pipeline(cfg: &CliConfig) -> Result<(), String> {
    if let Some(ref synth_dir) = cfg.synthetic_out {
        generate_synthetic_dataset(
            synth_dir,
            cfg.synthetic_species,
            cfg.synthetic_families,
            0.5,
            cfg.synthetic_seed,
        )
        .map_err(|e| format!("synthetic dataset generation failed: {e}"))?;
        println!(
            "generated synthetic dataset: {} ({} species, {} families, seed={})",
            synth_dir.display(),
            cfg.synthetic_species,
            cfg.synthetic_families,
            cfg.synthetic_seed
        );
        return Ok(());
    }

    if cfg.info {
        print_info(cfg);
        return Ok(());
    }

    let proteomes_dir = cfg
        .proteomes_dir
        .as_ref()
        .ok_or("missing required -f <proteomes_dir>")?;
    let output_dir = cfg
        .output_dir
        .as_ref()
        .ok_or("missing required -o <output_dir>")?;

    let device = resolve_device(cfg.device);
    if let Some(ref reason) = device.fallback_reason {
        eprintln!("[orthofinder-fast] device fallback: {reason}");
    }

    let probes = probe_all(
        &cfg.search_tool,
        &cfg.msa_tool,
        &cfg.tree_tool,
        &cfg.overrides,
        cfg.allow_unqualified_backends,
    );

    if cfg.dry_run {
        print_info(cfg);
        println!("plan: proteomes={} output={} threads={} inflation={}", proteomes_dir.display(), output_dir.display(), cfg.threads, cfg.inflation);
        return Ok(());
    }

    let working_dir = output_dir.join("WorkingDirectory");
    let og_dir = output_dir.join("Orthogroups");
    let stats_dir = output_dir.join("Comparative_Genomics_Statistics");
    fs::create_dir_all(&working_dir).map_err(|e| format!("create working dir: {e}"))?;
    let mut checkpoints = if cfg.resume {
        CheckpointStore::load(&working_dir)
    } else {
        CheckpointStore::empty(&working_dir)
    };
    let mut timings = Vec::new();

    // Stage 1: Ingest proteomes & build canonical ID maps.
    let t0 = Instant::now();
    let index = ingest_proteomes(proteomes_dir).map_err(|e| format!("ingest failed: {e}"))?;
    let ingest_key = sha256_hex(format!("ingest:v{VERSION}:{}", index.content_sha256).as_bytes());
    let ingest_cached = cfg.resume && checkpoints.is_valid("ingest", &ingest_key, &working_dir);
    if !ingest_cached {
        write_id_maps(&index, &working_dir).map_err(|e| format!("write id maps: {e}"))?;
        checkpoints
            .record(
                "ingest",
                &ingest_key,
                &working_dir,
                &["SpeciesIDs.txt", "SequenceIDs.txt"],
            )
            .map_err(|e| format!("checkpoint ingest: {e}"))?;
    }
    timings.push(StageTiming {
        stage: "ingest".to_string(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        cached: ingest_cached,
    });

    // Stage 2: All-vs-all similarity search (or precomputed --blast-hits).
    let t1 = Instant::now();
    let hits_path = if let Some(ref pre) = cfg.blast_hits {
        if !pre.is_file() {
            return Err(format!("--blast-hits file not found: {}", pre.display()));
        }
        pre.clone()
    } else {
        working_dir.join("all_vs_all.outfmt6")
    };
    let search_probe = find_probe(&probes, Stage::Search);
    let search_key = sha256_hex(
        format!(
            "search:v{VERSION}:{}:{}:{}:{:.3e}",
            index.content_sha256,
            if cfg.blast_hits.is_some() {
                "precomputed"
            } else {
                &search_probe.name
            },
            hits_path.display(),
            cfg.evalue_max
        )
        .as_bytes(),
    );
    let mut search_cached = false;
    if cfg.blast_hits.is_none() {
        search_cached = cfg.resume && checkpoints.is_valid("search", &search_key, &working_dir);
        if !search_cached {
            match search_probe.kind {
                BackendKind::FastBio | BackendKind::Stock => {
                    let bin = search_probe.path.as_ref().ok_or("missing search path")?;
                    run_diamond_all_vs_all(
                        bin,
                        &index,
                        &working_dir,
                        cfg.threads,
                        cfg.evalue_max,
                        &hits_path,
                    )?;
                }
                BackendKind::Builtin => {
                    builtin_kmer_search(&index, 4, 2, &hits_path)
                        .map_err(|e| format!("builtin k-mer search failed: {e}"))?;
                }
                BackendKind::Missing => {
                    return Err(
                        "no diamond-fast/diamond binary found on PATH; supply --blast-hits <file>, \
                         --search-bin <path>, or explicit -S builtin"
                            .to_string(),
                    );
                }
            }
            checkpoints
                .record("search", &search_key, &working_dir, &["all_vs_all.outfmt6"])
                .map_err(|e| format!("checkpoint search: {e}"))?;
        }
    }
    timings.push(StageTiming {
        stage: "search".to_string(),
        elapsed_ms: t1.elapsed().as_secs_f64() * 1e3,
        cached: search_cached,
    });

    // Stage 3: Native parallel length-normalized RBH & orthogroup graph construction.
    let t2 = Instant::now();
    let norm_key = sha256_hex(
        format!(
            "normalize:v{VERSION}:{search_key}:{:.3e}:{}",
            cfg.evalue_max,
            index.sequences.len()
        )
        .as_bytes(),
    );
    let abc_path = working_dir.join("OrthoFinderGraph.abc");
    let norm_cached = cfg.resume && checkpoints.is_valid("normalize", &norm_key, &working_dir);
    let (edges, edges_count) = if norm_cached {
        let loaded = load_abc_graph(&abc_path, &index)?;
        let c = loaded.len();
        (Some(loaded), c)
    } else {
        let (hits, _total) = parse_outfmt6_hits(&hits_path, &index, cfg.evalue_max)
            .map_err(|e| format!("parse hits failed: {e}"))?;
        let graph = build_normalized_graph(
            &index,
            &hits,
            &NormParams {
                threads: cfg.threads,
                evalue_max: cfg.evalue_max,
                ..NormParams::default()
            },
        );
        write_abc_graph(&index, &graph.edges, &abc_path)
            .map_err(|e| format!("write abc graph: {e}"))?;
        checkpoints
            .record("normalize", &norm_key, &working_dir, &["OrthoFinderGraph.abc"])
            .map_err(|e| format!("checkpoint normalize: {e}"))?;
        let c = graph.edges.len();
        (Some(graph.edges), c)
    };
    timings.push(StageTiming {
        stage: "normalize".to_string(),
        elapsed_ms: t2.elapsed().as_secs_f64() * 1e3,
        cached: norm_cached,
    });

    // Stage 4: MCL clustering (external mcl-fast / mcl with #20 guard, or pure-Rust builtin).
    let t3 = Instant::now();
    let cluster_probe = find_probe(&probes, Stage::Cluster);
    let use_builtin = cfg.builtin_mcl || cluster_probe.kind == BackendKind::Builtin;
    if !use_builtin {
        check_mcl_fast_graph_guard(cluster_probe, edges_count, cfg.allow_unqualified_backends)?;
    }
    let cluster_backend_label = if use_builtin {
        "builtin-mcl"
    } else {
        &cluster_probe.name
    };
    let cluster_key = sha256_hex(
        format!(
            "cluster:v{VERSION}:{norm_key}:{cluster_backend_label}:{:.4}",
            cfg.inflation
        )
        .as_bytes(),
    );
    let clusters_path = working_dir.join("Clusters.txt");
    let cluster_cached = cfg.resume && checkpoints.is_valid("cluster", &cluster_key, &working_dir);
    let clusters = if cluster_cached {
        parse_mcl_clusters(&clusters_path, &index)?
    } else {
        let computed = if use_builtin {
            let edge_slice = edges.as_deref().unwrap_or(&[]);
            cluster_mcl(
                index.sequences.len(),
                edge_slice,
                MclParams {
                    inflation: cfg.inflation,
                    ..MclParams::default()
                },
            )
        } else {
            let bin = cluster_probe.path.as_ref().ok_or("missing mcl path")?;
            let raw_out = working_dir.join("mcl_raw.clusters");
            run_external_mcl(bin, &abc_path, &raw_out, cfg.inflation, cfg.threads)?;
            parse_mcl_clusters(&raw_out, &index)?
        };
        write_clusters_file(&computed, &index, &clusters_path)
            .map_err(|e| format!("write clusters: {e}"))?;
        checkpoints
            .record("cluster", &cluster_key, &working_dir, &["Clusters.txt"])
            .map_err(|e| format!("checkpoint cluster: {e}"))?;
        computed
    };
    timings.push(StageTiming {
        stage: "cluster".to_string(),
        elapsed_ms: t3.elapsed().as_secs_f64() * 1e3,
        cached: cluster_cached,
    });

    // Stage 5: Write deterministic OrthoFinder-compatible outputs & provenance manifest.
    let t4 = Instant::now();
    let stats =
        write_orthogroups(&index, &clusters, &og_dir).map_err(|e| format!("write OGs: {e}"))?;
    timings.push(StageTiming {
        stage: "orthogroups".to_string(),
        elapsed_ms: t4.elapsed().as_secs_f64() * 1e3,
        cached: false,
    });

    write_manifest(
        &stats_dir.join("orthofinder_fast_manifest.json"),
        &ManifestContext {
            device: &device,
            probes: &probes,
            timings: &timings,
            stats: &stats,
            content_sha256: &index.content_sha256,
            threads: cfg.threads,
            inflation: cfg.inflation,
            edges_count,
        },
    )
    .map_err(|e| format!("write manifest: {e}"))?;

    println!(
        "orthofinder-fast done: species={} genes={} orthogroups={} single_copy={} unassigned={} edges={} backend={} device={}",
        index.species.len(),
        stats.total_genes,
        stats.num_orthogroups,
        stats.single_copy_orthogroups,
        stats.unassigned_genes,
        edges_count,
        cluster_backend_label,
        device.selected
    );
    Ok(())
}

fn load_abc_graph(path: &Path, index: &ProteomeIndex) -> Result<Vec<(u32, u32, f64)>, String> {
    let file = fs::File::open(path).map_err(|e| format!("open abc {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut edges = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read abc: {e}"))?;
        let mut it = line.split_whitespace();
        let (Some(u_s), Some(v_s), Some(w_s)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let (Some(u), Some(v), Ok(w)) = (
            resolve_seq_id(index, u_s),
            resolve_seq_id(index, v_s),
            w_s.parse::<f64>(),
        ) else {
            continue;
        };
        edges.push((u, v, w));
    }
    Ok(edges)
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(2);
        }
    };
    if let Err(e) = run_pipeline(&cfg) {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
