use grasp_fast::cluster::{cluster_agglomerative, Pocket};
use grasp_fast::cpu_engine::CpuEngine;
use grasp_fast::cuda_engine::CudaEngine;
use grasp_fast::featurize::featurize_protein;
use grasp_fast::graph::GraspGraph;
use grasp_fast::pdb::parse_structure_file;
use grasp_fast::weights::{default_weights_path, GraspWeights};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceMode {
    Auto,
    Cpu,
    Cuda,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Json,
    Tsv,
}

struct CliArgs {
    input: PathBuf,
    out_dir: PathBuf,
    weights: Option<PathBuf>,
    device: DeviceMode,
    format: OutputFormat,
    graph_bin: bool,
    threads: usize,
    prob_threshold: f32,
    distance_threshold: f64,
    gpu_id: i32,
}

fn print_usage() {
    eprintln!(
        "grasp-fast 0.1.0 — Standalone native Rust + C + CUDA GrASP GATv2 pocket predictor\n\
         \n\
         USAGE:\n\
           grasp-fast predict <pdb_or_dir> -o <out_dir> [OPTIONS]\n\
           grasp-fast predict-graph <gbin_or_dir> -o <out_dir> [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           -o, --out <dir>              Output directory (required)\n\
           --device <auto|cpu|cuda>     Compute device (default: auto)\n\
           --gpu-id <int>               CUDA device index (default: 0)\n\
           --weights <path>             Path to .grsp weights binary\n\
           --format <json|tsv>          Output format (default: json)\n\
           --graph-bin                  Treat input as pre-exported .gbin PyG graph(s)\n\
           --threads <N>                CPU worker threads for directory batches (default: 1)\n\
           --prob-threshold <float>     Surface atom probability threshold (default: 0.3)\n\
           --distance-threshold <float> Average-linkage clustering distance A (default: 15.0)\n\
           -h, --help                   Show this help"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        std::process::exit(0);
    }
    if args[1] == "--version" || args[1] == "-V" {
        println!("grasp-fast 0.1.0");
        std::process::exit(0);
    }

    let mut graph_bin = false;
    let start_idx = match args[1].as_str() {
        "predict" => 2,
        "predict-graph" => {
            graph_bin = true;
            2
        }
        _ => 1,
    };

    let mut input: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut weights: Option<PathBuf> = None;
    let mut device = DeviceMode::Auto;
    let mut format = OutputFormat::Json;
    let mut threads = 1usize;
    let mut prob_threshold = 0.3f32;
    let mut distance_threshold = 15.0f64;
    let mut gpu_id = 0i32;

    let mut i = start_idx;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).ok_or("Missing value for -o")?));
            }
            "--weights" => {
                i += 1;
                weights = Some(PathBuf::from(args.get(i).ok_or("Missing value for --weights")?));
            }
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing value for --device")?;
                device = match v.as_str() {
                    "auto" => DeviceMode::Auto,
                    "cpu" => DeviceMode::Cpu,
                    "cuda" | "gpu" => DeviceMode::Cuda,
                    _ => return Err(format!("Invalid --device: {v}")),
                };
            }
            "--gpu-id" => {
                i += 1;
                gpu_id = args
                    .get(i)
                    .ok_or("Missing value for --gpu-id")?
                    .parse()
                    .map_err(|_| "Invalid --gpu-id")?;
            }
            "--format" => {
                i += 1;
                let v = args.get(i).ok_or("Missing value for --format")?;
                format = match v.as_str() {
                    "json" => OutputFormat::Json,
                    "tsv" => OutputFormat::Tsv,
                    _ => return Err(format!("Invalid --format: {v}")),
                };
            }
            "--graph-bin" => {
                graph_bin = true;
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("Missing value for --threads")?
                    .parse()
                    .map_err(|_| "Invalid --threads")?;
                threads = threads.max(1);
            }
            "--prob-threshold" => {
                i += 1;
                prob_threshold = args
                    .get(i)
                    .ok_or("Missing value for --prob-threshold")?
                    .parse()
                    .map_err(|_| "Invalid --prob-threshold")?;
            }
            "--distance-threshold" => {
                i += 1;
                distance_threshold = args
                    .get(i)
                    .ok_or("Missing value for --distance-threshold")?
                    .parse()
                    .map_err(|_| "Invalid --distance-threshold")?;
            }
            other if !other.starts_with('-') && input.is_none() => {
                input = Some(PathBuf::from(other));
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
        i += 1;
    }

    Ok(CliArgs {
        input: input.ok_or("Missing input PDB/directory")?,
        out_dir: out_dir.ok_or("Missing -o <out_dir>")?,
        weights,
        device,
        format,
        graph_bin,
        threads,
        prob_threshold,
        distance_threshold,
        gpu_id,
    })
}

fn collect_inputs(path: &Path, graph_bin: bool) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(format!("Input path not found: {}", path.display()));
    }
    let mut files = Vec::new();
    let entries = fs::read_dir(path).map_err(|e| format!("read_dir failed: {e}"))?;
    for e in entries {
        let p = e.map_err(|e| e.to_string())?.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ok = if graph_bin {
            ext == "gbin"
        } else {
            matches!(ext.as_str(), "pdb" | "ent" | "cif" | "mmcif")
        };
        if ok {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

fn write_json_output(
    out_path: &Path,
    entry_id: &str,
    backend: &str,
    graph: &GraspGraph,
    probs: &[f32],
    pockets: &[Pocket],
    featurize_ms: f64,
    infer_ms: f64,
) -> Result<(), String> {
    let f = File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::new(f);

    // Per-residue max and mean surface-atom probabilities
    let mut res_vals: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut surf_indices = Vec::new();
    for i in 0..graph.n_nodes {
        if graph.surf_mask[i] {
            surf_indices.push(i);
            if i < graph.meta.len() {
                let am = &graph.meta[i];
                let ic = if am.icode == ' ' {
                    String::new()
                } else {
                    am.icode.to_string()
                };
                let key = format!("{}:{}{}", am.chain, am.resseq, ic);
                res_vals.entry(key).or_default().push(probs[i]);
            }
        }
    }

    writeln!(w, "{{").map_err(|e| e.to_string())?;
    writeln!(w, "  \"entry_id\": \"{entry_id}\",").map_err(|e| e.to_string())?;
    writeln!(w, "  \"backend\": \"{backend}\",").map_err(|e| e.to_string())?;
    writeln!(w, "  \"n_nodes\": {},", graph.n_nodes).map_err(|e| e.to_string())?;
    writeln!(w, "  \"n_edges\": {},", graph.n_edges).map_err(|e| e.to_string())?;
    writeln!(w, "  \"n_surface_atoms\": {},", surf_indices.len()).map_err(|e| e.to_string())?;
    writeln!(w, "  \"featurize_ms\": {:.3},", featurize_ms).map_err(|e| e.to_string())?;
    writeln!(w, "  \"infer_ms\": {:.3},", infer_ms).map_err(|e| e.to_string())?;
    writeln!(w, "  \"n_pockets\": {},", pockets.len()).map_err(|e| e.to_string())?;

    // Pockets
    writeln!(w, "  \"pockets\": [").map_err(|e| e.to_string())?;
    for (pi, pk) in pockets.iter().enumerate() {
        let comma = if pi + 1 < pockets.len() { "," } else { "" };
        let rkeys: Vec<String> = pk.residue_keys.iter().map(|s| format!("\"{s}\"")).collect();
        writeln!(
            w,
            "    {{\"rank\": {}, \"name\": \"{}\", \"score\": {:.6}, \"probability\": {:.6}, \"max_atom_probability\": {:.6}, \"surf_atoms\": {}, \"center\": [{:.4}, {:.4}, {:.4}], \"residues\": [{}]}}{comma}",
            pk.rank,
            pk.name,
            pk.score,
            pk.probability,
            pk.max_atom_probability,
            pk.surf_atoms,
            pk.center[0],
            pk.center[1],
            pk.center[2],
            rkeys.join(", ")
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(w, "  ],").map_err(|e| e.to_string())?;

    // Per-residue max probabilities
    writeln!(w, "  \"per_residue_prob_max\": {{").map_err(|e| e.to_string())?;
    let n_res = res_vals.len();
    for (ri, (k, vals)) in res_vals.iter().enumerate() {
        let max_p = vals.iter().copied().fold(0.0f32, f32::max);
        let comma = if ri + 1 < n_res { "," } else { "" };
        writeln!(w, "    \"{k}\": {:.6}{comma}", max_p).map_err(|e| e.to_string())?;
    }
    writeln!(w, "  }},").map_err(|e| e.to_string())?;

    // Surface atom arrays
    write!(w, "  \"surface_atom_indices\": [").map_err(|e| e.to_string())?;
    for (k, &i) in surf_indices.iter().enumerate() {
        if k > 0 {
            write!(w, ",").map_err(|e| e.to_string())?;
        }
        write!(w, "{}", graph.atom_index[i]).map_err(|e| e.to_string())?;
    }
    writeln!(w, "],").map_err(|e| e.to_string())?;

    write!(w, "  \"surface_probs\": [").map_err(|e| e.to_string())?;
    for (k, &i) in surf_indices.iter().enumerate() {
        if k > 0 {
            write!(w, ",").map_err(|e| e.to_string())?;
        }
        write!(w, "{:.7}", probs[i]).map_err(|e| e.to_string())?;
    }
    writeln!(w, "]").map_err(|e| e.to_string())?;
    writeln!(w, "}}").map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn write_tsv_output(
    out_path: &Path,
    graph: &GraspGraph,
    probs: &[f32],
) -> Result<(), String> {
    let f = File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "atom_index\tchain\tresseq\ticode\tresname\tatom_name\tx\ty\tz\tprob_pos")
        .map_err(|e| e.to_string())?;
    for i in 0..graph.n_nodes {
        if !graph.surf_mask[i] {
            continue;
        }
        let c = graph.coords[i];
        if i < graph.meta.len() {
            let m = &graph.meta[i];
            let res = std::str::from_utf8(&m.resname).unwrap_or("UNK");
            let ic = if m.icode == ' ' { "-" } else { &m.icode.to_string() };
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.7}",
                graph.atom_index[i], m.chain, m.resseq, ic, res, m.atom_name, c[0], c[1], c[2], probs[i]
            )
            .map_err(|e| e.to_string())?;
        } else {
            writeln!(
                w,
                "{}\t-\t0\t-\tUNK\tUNK\t{:.4}\t{:.4}\t{:.4}\t{:.7}",
                graph.atom_index[i], c[0], c[1], c[2], probs[i]
            )
            .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };

    let t_total = Instant::now();
    let weights_path = cli
        .weights
        .unwrap_or_else(|| default_weights_path().expect("weights path"));
    let weights = match GraspWeights::load(&weights_path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("Error loading weights {}: {e}", weights_path.display());
            std::process::exit(1);
        }
    };

    fs::create_dir_all(&cli.out_dir).unwrap_or_else(|e| {
        eprintln!("Error creating out dir {}: {e}", cli.out_dir.display());
        std::process::exit(1);
    });

    let inputs = match collect_inputs(&cli.input, cli.graph_bin) {
        Ok(v) if !v.is_empty() => v,
        Ok(_) => {
            eprintln!("No matching input files found in {}", cli.input.display());
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };

    // Initialize backend (CUDA if requested/available, else CPU SIMD)
    let mut cuda_engine: Option<CudaEngine> = match cli.device {
        DeviceMode::Cpu => None,
        DeviceMode::Cuda => match CudaEngine::try_new(cli.gpu_id, &weights) {
            Ok(eng) => Some(eng),
            Err(e) => {
                eprintln!("Error: --device cuda requested but CUDA init failed: {e}");
                std::process::exit(1);
            }
        },
        DeviceMode::Auto => CudaEngine::try_new(cli.gpu_id, &weights).ok(),
    };

    let cpu_engine = if cuda_engine.is_none() {
        Some(CpuEngine::new(weights))
    } else {
        None
    };

    let backend_label = if let Some(ref cu) = cuda_engine {
        format!("cuda:{}", cu.device_name)
    } else {
        format!("cpu:{}", cpu_engine.as_ref().unwrap().simd.name())
    };
    eprintln!(
        "[grasp-fast] backend={} weights={} files={}",
        backend_label,
        weights_path.display(),
        inputs.len()
    );

    let mut total_feat_ms = 0.0f64;
    let mut total_infer_ms = 0.0f64;

    if let Some(ref mut cu) = cuda_engine {
        for path in &inputs {
            let eid = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("structure");
            let t0 = Instant::now();
            let graph = if cli.graph_bin {
                GraspGraph::from_gbin(path).unwrap_or_else(|e| {
                    eprintln!("Error loading {}: {e}", path.display());
                    std::process::exit(1);
                })
            } else {
                let atoms = parse_structure_file(path).unwrap_or_else(|e| {
                    eprintln!("Error parsing {}: {e}", path.display());
                    std::process::exit(1);
                });
                featurize_protein(&atoms, 1e-4, 5.0, 1)
            };
            let feat_ms = t0.elapsed().as_secs_f64() * 1000.0;
            total_feat_ms += feat_ms;

            let t1 = Instant::now();
            let (_logits, probs) = cu.infer_graph(&graph).unwrap_or_else(|e| {
                eprintln!("CUDA inference failed on {eid}: {e}");
                std::process::exit(1);
            });
            let infer_ms = t1.elapsed().as_secs_f64() * 1000.0;
            total_infer_ms += infer_ms;

            let pockets = cluster_agglomerative(
                &graph.coords,
                &probs,
                &graph.surf_mask,
                &graph.meta,
                cli.prob_threshold,
                cli.distance_threshold,
            );

            let ext = if cli.format == OutputFormat::Json { "json" } else { "tsv" };
            let out_path = cli.out_dir.join(format!("{eid}.{ext}"));
            match cli.format {
                OutputFormat::Json => write_json_output(
                    &out_path,
                    eid,
                    &backend_label,
                    &graph,
                    &probs,
                    &pockets,
                    feat_ms,
                    infer_ms,
                ),
                OutputFormat::Tsv => write_tsv_output(&out_path, &graph, &probs),
            }
            .unwrap_or_else(|e| {
                eprintln!("Write error: {e}");
                std::process::exit(1);
            });
        }
        eprintln!(
            "[grasp-fast] done {} structures in {:.3}s (feat={:.1}ms infer={:.1}ms peak_vram={:.2} MiB)",
            inputs.len(),
            t_total.elapsed().as_secs_f64(),
            total_feat_ms,
            total_infer_ms,
            (cu.peak_vram_bytes() as f64) / (1024.0 * 1024.0)
        );
    } else {
        let cpu = cpu_engine.as_ref().unwrap();
        let n_workers = cli.threads.min(inputs.len()).max(1);
        if n_workers == 1 {
            for path in &inputs {
                let eid = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("structure");
                let t0 = Instant::now();
                let graph = if cli.graph_bin {
                    GraspGraph::from_gbin(path).unwrap_or_else(|e| {
                        eprintln!("Error loading {}: {e}", path.display());
                        std::process::exit(1);
                    })
                } else {
                    let atoms = parse_structure_file(path).unwrap_or_else(|e| {
                        eprintln!("Error parsing {}: {e}", path.display());
                        std::process::exit(1);
                    });
                    featurize_protein(&atoms, 1e-4, 5.0, 1)
                };
                let feat_ms = t0.elapsed().as_secs_f64() * 1000.0;
                total_feat_ms += feat_ms;

                let t1 = Instant::now();
                let (_logits, probs) = cpu.infer_graph(&graph);
                let infer_ms = t1.elapsed().as_secs_f64() * 1000.0;
                total_infer_ms += infer_ms;

                let pockets = cluster_agglomerative(
                    &graph.coords,
                    &probs,
                    &graph.surf_mask,
                    &graph.meta,
                    cli.prob_threshold,
                    cli.distance_threshold,
                );

                let ext = if cli.format == OutputFormat::Json { "json" } else { "tsv" };
                let out_path = cli.out_dir.join(format!("{eid}.{ext}"));
                match cli.format {
                    OutputFormat::Json => write_json_output(
                        &out_path,
                        eid,
                        &backend_label,
                        &graph,
                        &probs,
                        &pockets,
                        feat_ms,
                        infer_ms,
                    ),
                    OutputFormat::Tsv => write_tsv_output(&out_path, &graph, &probs),
                }
                .unwrap_or_else(|e| {
                    eprintln!("Write error: {e}");
                    std::process::exit(1);
                });
            }
        } else {
            let chunk_size = (inputs.len() + n_workers - 1) / n_workers;
            std::thread::scope(|s| {
                for chunk in inputs.chunks(chunk_size) {
                    let out_dir = &cli.out_dir;
                    let backend_label = &backend_label;
                    let fmt = cli.format;
                    let gbin = cli.graph_bin;
                    let p_thr = cli.prob_threshold;
                    let d_thr = cli.distance_threshold;
                    s.spawn(move || {
                        for path in chunk {
                            let eid = path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("structure");
                            let t0 = Instant::now();
                            let graph = if gbin {
                                GraspGraph::from_gbin(path).expect("load gbin")
                            } else {
                                let atoms = parse_structure_file(path).expect("parse pdb");
                                featurize_protein(&atoms, 1e-4, 5.0, 1)
                            };
                            let feat_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let t1 = Instant::now();
                            let (_logits, probs) = cpu.infer_graph(&graph);
                            let infer_ms = t1.elapsed().as_secs_f64() * 1000.0;
                            let pockets = cluster_agglomerative(
                                &graph.coords,
                                &probs,
                                &graph.surf_mask,
                                &graph.meta,
                                p_thr,
                                d_thr,
                            );
                            let ext = if fmt == OutputFormat::Json { "json" } else { "tsv" };
                            let out_path = out_dir.join(format!("{eid}.{ext}"));
                            match fmt {
                                OutputFormat::Json => write_json_output(
                                    &out_path,
                                    eid,
                                    backend_label,
                                    &graph,
                                    &probs,
                                    &pockets,
                                    feat_ms,
                                    infer_ms,
                                ),
                                OutputFormat::Tsv => write_tsv_output(&out_path, &graph, &probs),
                            }
                            .expect("write output");
                        }
                    });
                }
            });
        }
        eprintln!(
            "[grasp-fast] done {} structures in {:.3}s (threads={} feat={:.1}ms infer={:.1}ms)",
            inputs.len(),
            t_total.elapsed().as_secs_f64(),
            n_workers,
            total_feat_ms,
            total_infer_ms
        );
    }
}
