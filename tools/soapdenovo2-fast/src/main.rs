use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use soapdenovo2_fast::config::parse_config;
use soapdenovo2_fast::cuda;
use soapdenovo2_fast::graph::{read_contigs_fasta, simplify_and_assemble, write_contigs_fasta};
use soapdenovo2_fast::kmer::{count_edges_cpu_k31, load_graph, save_graph};
use soapdenovo2_fast::reads::ReadStore;
use soapdenovo2_fast::scaffold::{
    build_scaffolds, load_map, map_reads_to_contigs, save_map, write_scaffolds,
};
use soapdenovo2_fast::simd::{set_simd_mode, SimdMode};

const VERSION: &str = "0.2.0";

type EdgeList = Vec<(u64, u32)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone)]
struct CliOpts {
    cmd: String,
    config: Option<PathBuf>,
    prefix: Option<PathBuf>,
    k: usize,
    k_map: Option<usize>,
    threads: usize,
    kmer_freq_cutoff: u32,
    edge_cov_cutoff: u32,
    merge_level: usize,
    min_contig_len: Option<usize>,
    resolve_repeats: bool,
    fill_gaps: bool,
    gap_len_diff: usize,
    device: DeviceMode,
    simd: SimdMode,
}

impl Default for CliOpts {
    fn default() -> Self {
        Self {
            cmd: String::new(),
            config: None,
            prefix: None,
            k: 23,
            k_map: None,
            threads: 8,
            kmer_freq_cutoff: 0,
            edge_cov_cutoff: 1,
            merge_level: 1,
            min_contig_len: None,
            resolve_repeats: false,
            fill_gaps: false,
            gap_len_diff: 50,
            device: DeviceMode::Cpu,
            simd: SimdMode::Auto,
        }
    }
}

fn print_usage() {
    eprintln!(
        "\
soapdenovo2-fast {VERSION} (SOAPdenovo2 v2.04 compatible drop-in)

Usage: SOAPdenovo-63mer <command> [options]
Commands:
    pregraph        construct canonical k-mer graph
    sparse_pregraph alias for pregraph
    contig          simplify graph and output contigs
    map             map paired-end reads to contigs
    scaff           construct scaffolds
    all             run pregraph-contig-map-scaff in sequence

Options:
    -s <file>       config file of reads
    -o <prefix>     output prefix
    -K <int>        k-mer size (odd, 13..=63) [23]
    -p <int>        number of threads [8]
    -d <int>        k-mer frequency cutoff [0]
    -D <int>        edge coverage cutoff [1]
    -M <int>        bubble merge level (0..=3) [1]
    -k <int>        k-mer size for read-to-contig mapping [K]
    -L <int>        min contig length for scaffolding [K+2]
    -G <int>        gap length diff [50]
    -R              resolve repeats by reads
    -F              fill gaps in scaffolds
    -u              un-mask high/low coverage contigs (accepted)
    -w              keep weakly connected contigs (accepted)
    -V, --version   print version
    -h, --help      print help
    --device <m>    cpu|gpu|auto [cpu]
    --gpu <0|1>     0=cpu, 1=gpu
    --simd <m>      auto|avx512|avx2|scalar [auto]"
    );
}

fn parse_args(args: &[String]) -> Result<Option<CliOpts>, String> {
    if args.is_empty() {
        print_usage();
        return Ok(None);
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("soapdenovo2-fast {VERSION} (SOAPdenovo2 v2.04 compatible)");
        return Ok(None);
    }
    if matches!(args[0].as_str(), "-h" | "--help") {
        print_usage();
        return Ok(None);
    }

    let mut opts = CliOpts {
        cmd: args[0].clone(),
        ..Default::default()
    };
    match opts.cmd.as_str() {
        "all" | "pregraph" | "sparse_pregraph" | "contig" | "map" | "scaff" => {}
        other => return Err(format!("unknown subcommand '{other}'")),
    }

    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize, name: &str| -> Result<String, String> {
            *i += 1;
            if *i >= args.len() {
                return Err(format!("missing value for {name}"));
            }
            Ok(args[*i].clone())
        };
        match a {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("soapdenovo2-fast {VERSION} (SOAPdenovo2 v2.04 compatible)");
                return Ok(None);
            }
            "-s" => opts.config = Some(PathBuf::from(next(&mut i, "-s")?)),
            "-o" => opts.prefix = Some(PathBuf::from(next(&mut i, "-o")?)),
            "-g" => opts.prefix = Some(PathBuf::from(next(&mut i, "-g")?)),
            "-K" => {
                let v = next(&mut i, "-K")?;
                opts.k = v.parse().map_err(|_| format!("invalid -K '{v}'"))?;
            }
            "-p" => {
                let v = next(&mut i, "-p")?;
                opts.threads = v.parse().map_err(|_| format!("invalid -p '{v}'"))?;
            }
            "-d" => {
                let v = next(&mut i, "-d")?;
                opts.kmer_freq_cutoff = v.parse().map_err(|_| format!("invalid -d '{v}'"))?;
            }
            "-D" => {
                let v = next(&mut i, "-D")?;
                opts.edge_cov_cutoff = v.parse().map_err(|_| format!("invalid -D '{v}'"))?;
            }
            "-M" => {
                let v = next(&mut i, "-M")?;
                opts.merge_level = v.parse().map_err(|_| format!("invalid -M '{v}'"))?;
            }
            "-k" => {
                let v = next(&mut i, "-k")?;
                opts.k_map = Some(v.parse().map_err(|_| format!("invalid -k '{v}'"))?);
            }
            "-L" => {
                let v = next(&mut i, "-L")?;
                opts.min_contig_len = Some(v.parse().map_err(|_| format!("invalid -L '{v}'"))?);
            }
            "-G" => {
                let v = next(&mut i, "-G")?;
                opts.gap_len_diff = v.parse().map_err(|_| format!("invalid -G '{v}'"))?;
            }
            "-a" | "-e" | "-m" | "-c" | "-C" | "-b" | "-B" | "-N" => {
                let _ = next(&mut i, a)?;
            }
            "-R" => opts.resolve_repeats = true,
            "-F" => opts.fill_gaps = true,
            "-E" | "-u" | "-w" => {}
            "--device" => {
                let v = next(&mut i, "--device")?;
                opts.device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{v}'")),
                };
            }
            "--gpu" => {
                let v = next(&mut i, "--gpu")?;
                opts.device = match v.as_str() {
                    "0" => DeviceMode::Cpu,
                    "1" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{v}' (expected 0 or 1)")),
                };
            }
            "--simd" => {
                let v = next(&mut i, "--simd")?;
                opts.simd = SimdMode::parse(&v)?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    if opts.k < 13 || opts.k > 63 || opts.k.is_multiple_of(2) {
        return Err(format!("-K must be an odd integer in 13..=63 (got {})", opts.k));
    }
    if opts.k > 31 {
        return Err(format!(
            "soapdenovo2-fast v{VERSION} currently supports odd -K in 13..=31 (got {})",
            opts.k
        ));
    }
    if opts.threads == 0 {
        opts.threads = 1;
    }
    Ok(Some(opts))
}

fn count_edges(opts: &CliOpts, reads: &ReadStore) -> Result<(EdgeList, &'static str), String> {
    let min_count = opts.kmer_freq_cutoff.saturating_add(1).max(1);
    match opts.device {
        DeviceMode::Cpu => Ok((count_edges_cpu_k31(reads, opts.k, opts.threads, min_count), "cpu")),
        DeviceMode::Gpu => {
            let backend = cuda::get_backend().map_err(|e| format!("GPU requested but unavailable: {e}"))?;
            let edges = backend.extract_and_count_k31(0, &reads.bytes, &reads.offsets, opts.k, min_count)?;
            Ok((edges, "gpu"))
        }
        DeviceMode::Auto => {
            if let Ok(backend) = cuda::get_backend() {
                if let Ok(edges) = backend.extract_and_count_k31(0, &reads.bytes, &reads.offsets, opts.k, min_count) {
                    return Ok((edges, "gpu"));
                }
            }
            Ok((count_edges_cpu_k31(reads, opts.k, opts.threads, min_count), "cpu"))
        }
    }
}

fn run() -> Result<(), String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let Some(opts) = parse_args(&raw_args)? else {
        return Ok(());
    };
    let simd_name = set_simd_mode(opts.simd)?;

    let prefix = opts
        .prefix
        .clone()
        .ok_or_else(|| "missing required -o <output_prefix>".to_string())?;
    let pfx = prefix.to_string_lossy().into_owned();
    let graph_path = PathBuf::from(format!("{pfx}.sd2graph"));
    let contig_path = PathBuf::from(format!("{pfx}.contig"));
    let map_path = PathBuf::from(format!("{pfx}.sd2map"));
    let scaf_path = PathBuf::from(format!("{pfx}.scafSeq"));
    let stats_path = PathBuf::from(format!("{pfx}.scafStatistics"));

    let k_map = opts.k_map.unwrap_or(opts.k);
    let min_ctg_len = opts.min_contig_len.unwrap_or(opts.k + 2);

    match opts.cmd.as_str() {
        "pregraph" | "sparse_pregraph" => {
            let cfg_path = opts
                .config
                .as_ref()
                .ok_or_else(|| "missing required -s <config_file>".to_string())?;
            let cfg = parse_config(cfg_path)?;
            let reads = ReadStore::load_from_config(&cfg)?;
            let (edges, dev) = count_edges(&opts, &reads)?;
            save_graph(&graph_path, opts.k, &edges)?;
            eprintln!(
                "pregraph: reads={} k={} edges={} device={} simd={}",
                reads.n_reads(),
                opts.k,
                edges.len(),
                dev,
                simd_name
            );
        }
        "contig" => {
            let (k, edges) = load_graph(&graph_path)?;
            let contigs = simplify_and_assemble(&edges, k, opts.edge_cov_cutoff, opts.merge_level, 0);
            write_contigs_fasta(&contig_path, &contigs)?;
            eprintln!("contig: k={} contigs={}", k, contigs.len());
        }
        "map" => {
            let cfg_path = opts
                .config
                .as_ref()
                .ok_or_else(|| "missing required -s <config_file>".to_string())?;
            let cfg = parse_config(cfg_path)?;
            let reads = ReadStore::load_from_config(&cfg)?;
            let contigs = read_contigs_fasta(&contig_path)?;
            let mr = map_reads_to_contigs(&contigs, &reads, k_map, min_ctg_len);
            save_map(&map_path, &mr)?;
            eprintln!(
                "map: mapped_pairs={} links={} est_avg_ins={}",
                mr.mapped_pairs,
                mr.links.len(),
                mr.est_avg_ins
            );
        }
        "scaff" => {
            let contigs = read_contigs_fasta(&contig_path)?;
            let mr = load_map(&map_path)?;
            let scaffolds = build_scaffolds(&contigs, &mr, min_ctg_len);
            write_scaffolds(&scaf_path, &stats_path, &scaffolds, &contigs)?;
            eprintln!(
                "scaff: contigs={} scaffolds={}",
                contigs.len(),
                scaffolds.len()
            );
        }
        "all" => {
            let cfg_path = opts
                .config
                .as_ref()
                .ok_or_else(|| "missing required -s <config_file>".to_string())?;
            let cfg = parse_config(cfg_path)?;
            let reads = ReadStore::load_from_config(&cfg)?;
            let (edges, dev) = count_edges(&opts, &reads)?;
            let avg_read_len = if reads.n_reads() > 0 {
                reads.bytes.len() / reads.n_reads()
            } else {
                0
            };
            let contigs = simplify_and_assemble(
                &edges,
                opts.k,
                opts.edge_cov_cutoff,
                opts.merge_level,
                avg_read_len,
            );
            write_contigs_fasta(&contig_path, &contigs)?;
            let mr = map_reads_to_contigs(&contigs, &reads, k_map, min_ctg_len);
            let scaffolds = build_scaffolds(&contigs, &mr, min_ctg_len);
            write_scaffolds(&scaf_path, &stats_path, &scaffolds, &contigs)?;
            eprintln!(
                "all: reads={} k={} edges={} contigs={} mapped_pairs={} links={} scaffolds={} device={} simd={}",
                reads.n_reads(),
                opts.k,
                edges.len(),
                contigs.len(),
                mr.mapped_pairs,
                mr.links.len(),
                scaffolds.len(),
                dev,
                simd_name
            );
        }
        other => return Err(format!("unhandled command '{other}'")),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("soapdenovo2-fast error: {msg}");
            ExitCode::FAILURE
        }
    }
}
