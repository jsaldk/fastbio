//! Drop-in CLI parser and dispatcher for `velveth` and `velvetg` plus FastBio flags.

use crate::assembly::{write_outputs, VelvetgOpts};
use crate::cuda_ffi::CudaBackend;
use crate::fast_graph::{run_assembly_fast_soa, FlatKmerIndex};
use crate::graph::{build_flat_kmer_shards_cpu, build_flat_kmers_cpu, FlatKmer, KmerEntry};
use crate::seqio::{load_inputs, FileFormat, InputSpec, ReadCategory};
use crate::simd::SimdMode;
use crate::vidx::{load_vidx_soa, save_vidx_shards, write_velvet_metadata};
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Program {
    Velveth,
    Velvetg,
}

#[derive(Debug, Clone)]
pub struct GlobalOpts {
    pub program: Option<Program>,
    pub device: DeviceMode,
    pub simd: SimdMode,
    pub threads: usize,
    pub rest: Vec<String>,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

pub fn parse_global_opts(args: &[String]) -> Result<GlobalOpts, String> {
    let mut program = None;
    if let Some(arg0) = args.first() {
        let base = Path::new(arg0)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if base == "velveth" || base == "velveth-fast" {
            program = Some(Program::Velveth);
        } else if base == "velvetg" || base == "velvetg-fast" {
            program = Some(Program::Velvetg);
        }
    }

    let mut device = DeviceMode::Cpu;
    let mut simd = SimdMode::Auto;
    let mut threads = default_threads();
    let mut rest = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--program" => {
                let v = args.get(i + 1).ok_or("--program requires velveth or velvetg")?;
                program = Some(match v.as_str() {
                    "velveth" => Program::Velveth,
                    "velvetg" => Program::Velvetg,
                    other => return Err(format!("unknown --program value: {other}")),
                });
                i += 2;
            }
            "velveth" if program.is_none() && rest.is_empty() => {
                program = Some(Program::Velveth);
                i += 1;
            }
            "velvetg" if program.is_none() && rest.is_empty() => {
                program = Some(Program::Velvetg);
                i += 1;
            }
            "--device" => {
                let v = args.get(i + 1).ok_or("--device requires cpu|gpu|auto")?;
                device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    other => return Err(format!("invalid --device value: {other}")),
                };
                i += 2;
            }
            "--gpu" => {
                let v = args.get(i + 1).ok_or("--gpu requires 0 or 1")?;
                device = match v.as_str() {
                    "0" => DeviceMode::Cpu,
                    "1" => DeviceMode::Gpu,
                    other => return Err(format!("invalid --gpu value: {other} (expected 0|1)")),
                };
                i += 2;
            }
            "--simd" => {
                let v = args.get(i + 1).ok_or("--simd requires auto|avx512|avx2|scalar")?;
                simd = SimdMode::from_str_opt(v)?;
                i += 2;
            }
            "-t" | "--threads" => {
                let v = args.get(i + 1).ok_or("-t/--threads requires a positive integer")?;
                let n: usize = v.parse().map_err(|_| format!("invalid thread count: {v}"))?;
                if n == 0 {
                    return Err("thread count must be >= 1".into());
                }
                threads = n;
                i += 2;
            }
            _ => {
                rest.push(args[i].clone());
                i += 1;
            }
        }
    }

    Ok(GlobalOpts {
        program,
        device,
        simd,
        threads,
        rest,
    })
}

pub fn print_usage() {
    eprintln!(
        "velvet-fast 0.2.0 - clean-room high-performance drop-in for Velvet (velveth + velvetg)\n\
         \n\
         Usage:\n\
           velveth <directory> <hash_length> [[-file_format] [-read_type] [-separate|-interleaved] <file> ...] [options]\n\
           velvetg <directory> [options]\n\
           velvet-fast --program <velveth|velvetg> [args...]\n\
         \n\
         FastBio options:\n\
           --device cpu|gpu|auto   Compute device (default: cpu)\n\
           --gpu 0|1               Shortcut for --device cpu|gpu\n\
           --simd auto|avx512|avx2|scalar\n\
           -t, --threads N         Worker threads (default: online CPUs)"
    );
}

fn run_velveth(opts: &GlobalOpts) -> Result<(), String> {
    if opts.rest.is_empty() || opts.rest[0] == "-h" || opts.rest[0] == "--help" {
        print_usage();
        return Err("velveth requires <directory> and <hash_length>".into());
    }
    if opts.rest.len() < 2 {
        return Err("velveth requires <directory> and <hash_length>".into());
    }
    let dir = &opts.rest[0];
    let k_str = &opts.rest[1];
    let k: u32 = k_str
        .parse()
        .map_err(|_| format!("invalid hash_length '{k_str}' (expected odd integer 11..=31)"))?;
    if k < 11 || k > 31 {
        return Err(format!("hash_length {k} out of supported range (11..=31)"));
    }
    if k % 2 == 0 {
        return Err(format!("hash_length {k} must be odd"));
    }

    let mut cur_fmt = FileFormat::Auto;
    let mut cur_cat = ReadCategory::Short;
    let mut cur_sep = false;
    let mut strand_specific = false;
    let mut no_hash = false;
    let mut _create_binary = false;
    let mut specs: Vec<InputSpec> = Vec::new();
    let mut pending_paths: Vec<String> = Vec::new();

    let flush_spec = |specs: &mut Vec<InputSpec>,
                      pending: &mut Vec<String>,
                      fmt: FileFormat,
                      cat: ReadCategory,
                      sep: bool| {
        if !pending.is_empty() {
            specs.push(InputSpec {
                format: fmt,
                category: cat,
                separate: sep,
                paths: std::mem::take(pending),
            });
        }
    };

    for tok in &opts.rest[2..] {
        match tok.as_str() {
            "-fasta" | "-fasta.gz" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_fmt = FileFormat::Fasta;
            }
            "-fastq" | "-fastq.gz" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_fmt = FileFormat::Fastq;
            }
            "-raw" | "-raw.gz" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_fmt = FileFormat::Raw;
            }
            "-fmtAuto" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_fmt = FileFormat::Auto;
            }
            "-short" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_cat = ReadCategory::Short;
                cur_sep = false;
            }
            "-shortPaired" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_cat = ReadCategory::ShortPaired;
            }
            "-short2" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_cat = ReadCategory::Short2;
                cur_sep = false;
            }
            "-shortPaired2" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_cat = ReadCategory::ShortPaired2;
            }
            "-long" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_cat = ReadCategory::Long;
                cur_sep = false;
            }
            "-longPaired" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_cat = ReadCategory::LongPaired;
            }
            "-reference" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_cat = ReadCategory::Reference;
                cur_sep = false;
            }
            "-separate" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_sep = true;
            }
            "-interleaved" => {
                flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);
                cur_sep = false;
            }
            "-strand_specific" => strand_specific = true,
            "-noHash" => no_hash = true,
            "-create_binary" => _create_binary = true,
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(format!("unknown velveth option: {other}"));
            }
            _ => pending_paths.push(tok.clone()),
        }
    }
    flush_spec(&mut specs, &mut pending_paths, cur_fmt, cur_cat, cur_sep);

    if specs.is_empty() {
        return Err("velveth requires at least one input sequence file".into());
    }

    let t0 = Instant::now();
    let simd_resolved = opts.simd.resolve();
    let reads = load_inputs(&specs, simd_resolved)?;
    let t_read = t0.elapsed().as_secs_f64();

    let dir_path = Path::new(dir);
    fs::create_dir_all(dir_path)
        .map_err(|e| format!("cannot create output directory '{dir}': {e}"))?;

    let mut used_device = "cpu".to_string();
    let shards_opt: Option<Vec<Vec<FlatKmer>>> = if no_hash {
        None
    } else {
        let mut gpu_flat: Option<Vec<FlatKmer>> = None;
        if opts.device == DeviceMode::Gpu || opts.device == DeviceMode::Auto {
            match CudaBackend::try_load() {
                Ok(cuda) => {
                    match cuda.extract_kmers(&reads.codes, &reads.offsets, k, strand_specific) {
                        Ok(recs) => {
                            let mut flat: Vec<FlatKmer> = recs
                                .into_iter()
                                .map(|r| FlatKmer {
                                    key: r.key,
                                    entry: KmerEntry {
                                        count: r.count,
                                        edge_cov: r.edge_cov,
                                    },
                                })
                                .collect();
                            flat.sort_unstable_by_key(|r| r.key);
                            used_device = format!("gpu:cu{}:{}", cuda.toolkit_major, cuda.device_name);
                            gpu_flat = Some(flat);
                        }
                        Err(e) => {
                            if opts.device == DeviceMode::Gpu {
                                return Err(e);
                            }
                            eprintln!("velvet-fast: GPU fallback to CPU ({e})");
                        }
                    }
                }
                Err(e) => {
                    if opts.device == DeviceMode::Gpu {
                        return Err(format!("--device gpu requested but {e}"));
                    }
                }
            }
        }
        Some(match gpu_flat {
            Some(f) => vec![f],
            None => build_flat_kmer_shards_cpu(&reads, k, strand_specific, opts.threads),
        })
    };

    let n_kmers = save_vidx_shards(
        &dir_path.join("velvet_fast.vidx"),
        shards_opt,
        &reads,
        k,
        strand_specific,
    )?;

    let cmdline = env::args().collect::<Vec<_>>().join(" ");
    write_velvet_metadata(dir_path, k, reads.len(), reads.valid_bases, n_kmers, &cmdline)?;

    let t_total = t0.elapsed().as_secs_f64();
    eprintln!(
        "velveth-fast: reads={} valid_bases={} k={} kmers={} device={} simd={} threads={} read={:.3}s total={:.3}s",
        reads.len(),
        reads.valid_bases,
        k,
        n_kmers,
        used_device,
        SimdMode::active_name(simd_resolved),
        opts.threads,
        t_read,
        t_total
    );
    Ok(())
}

fn parse_yes_no(val: &str, flag: &str) -> Result<bool, String> {
    match val.to_ascii_lowercase().as_str() {
        "yes" | "true" | "1" => Ok(true),
        "no" | "false" | "0" => Ok(false),
        other => Err(format!("invalid value '{other}' for {flag} (expected yes|no)")),
    }
}

fn run_velvetg(opts: &GlobalOpts) -> Result<(), String> {
    if opts.rest.is_empty() || opts.rest[0] == "-h" || opts.rest[0] == "--help" {
        print_usage();
        return Err("velvetg requires <directory>".into());
    }
    let dir = opts.rest[0].clone();
    let mut vg = VelvetgOpts::new(dir.clone());
    vg.cmdline = env::args().collect::<Vec<_>>().join(" ");

    let mut i = 1usize;
    while i < opts.rest.len() {
        let a = opts.rest[i].as_str();
        let next = |idx: usize, flag: &str| -> Result<String, String> {
            opts.rest
                .get(idx + 1)
                .cloned()
                .ok_or_else(|| format!("{flag} requires an argument"))
        };
        match a {
            "-cov_cutoff" => {
                let v = next(i, a)?;
                if v == "auto" {
                    vg.cov_cutoff_auto = true;
                } else {
                    vg.cov_cutoff = Some(v.parse::<f64>().map_err(|_| format!("invalid -cov_cutoff: {v}"))?);
                }
                i += 2;
            }
            "-exp_cov" => {
                let v = next(i, a)?;
                if v == "auto" {
                    vg.exp_cov_auto = true;
                } else {
                    vg.exp_cov = Some(v.parse::<f64>().map_err(|_| format!("invalid -exp_cov: {v}"))?);
                }
                i += 2;
            }
            "-ins_length" | "-ins_length2" => {
                let v = next(i, a)?;
                vg.ins_length = Some(v.parse::<i64>().map_err(|_| format!("invalid {a}: {v}"))?);
                i += 2;
            }
            "-ins_length_sd" | "-ins_length2_sd" => {
                let v = next(i, a)?;
                vg.ins_length_sd = Some(v.parse::<i64>().map_err(|_| format!("invalid {a}: {v}"))?);
                i += 2;
            }
            "-min_contig_lgth" => {
                let v = next(i, a)?;
                vg.min_contig_lgth = Some(v.parse::<usize>().map_err(|_| format!("invalid {a}: {v}"))?);
                i += 2;
            }
            "-max_coverage" => {
                let v = next(i, a)?;
                vg.max_coverage = Some(v.parse::<f64>().map_err(|_| format!("invalid {a}: {v}"))?);
                i += 2;
            }
            "-scaffolding" => {
                let v = next(i, a)?;
                vg.scaffolding = parse_yes_no(&v, a)?;
                i += 2;
            }
            "-max_branch_length" => {
                let v = next(i, a)?;
                vg.max_branch_length = v.parse::<usize>().map_err(|_| format!("invalid {a}: {v}"))?;
                i += 2;
            }
            "-max_divergence" => {
                let v = next(i, a)?;
                vg.max_divergence = v.parse::<f64>().map_err(|_| format!("invalid {a}: {v}"))?;
                i += 2;
            }
            "-max_gap_count" => {
                let v = next(i, a)?;
                vg.max_gap_count = v.parse::<usize>().map_err(|_| format!("invalid {a}: {v}"))?;
                i += 2;
            }
            "-min_pair_count" => {
                let v = next(i, a)?;
                vg.min_pair_count = v.parse::<usize>().map_err(|_| format!("invalid {a}: {v}"))?;
                i += 2;
            }
            "-read_trkg" => {
                let v = next(i, a)?;
                vg.read_trkg = parse_yes_no(&v, a)?;
                i += 2;
            }
            "-amos_file" => {
                let v = next(i, a)?;
                vg.amos_file = parse_yes_no(&v, a)?;
                i += 2;
            }
            "-unused_reads" => {
                let v = next(i, a)?;
                vg.unused_reads = parse_yes_no(&v, a)?;
                i += 2;
            }
            other => return Err(format!("unknown velvetg option: {other}")),
        }
    }

    let t0 = Instant::now();
    let dir_path = Path::new(&dir);
    let vidx_path = dir_path.join("velvet_fast.vidx");
    if !vidx_path.exists() {
        return Err(format!(
            "missing '{}' - run velveth first",
            vidx_path.display()
        ));
    }
    let data = load_vidx_soa(&vidx_path)?;
    if data.keys.is_empty() && data.reads.is_empty() {
        return Err("vidx contains no k-mers and no reads".into());
    }
    let fidx = if data.keys.is_empty() {
        let flat = build_flat_kmers_cpu(&data.reads, data.k, data.strand_specific, opts.threads);
        FlatKmerIndex::from_sorted_flat(data.k, &flat)
    } else {
        FlatKmerIndex::from_soa(data.k, data.keys, data.counts, data.edges)
    };

    let res = run_assembly_fast_soa(fidx, &data.reads, &vg, opts.threads)?;
    write_outputs(dir_path, &res, data.k, &vg)?;

    eprintln!(
        "velvetg-fast: contigs={} n50={} max={} total={} tips_clipped={} bubbles_merged={} scaffold_joins={} time={:.3}s",
        res.contigs.len(),
        res.n50,
        res.max_len,
        res.total_len,
        res.tips_clipped,
        res.bubbles_merged,
        res.scaffold_joins,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let opts = parse_global_opts(args)?;
    match opts.program {
        Some(Program::Velveth) => run_velveth(&opts),
        Some(Program::Velvetg) => run_velvetg(&opts),
        None => {
            print_usage();
            Err("please invoke as velveth/velvetg or pass --program velveth|velvetg".into())
        }
    }
}
