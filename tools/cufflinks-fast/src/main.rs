mod assemble;
mod bgzf;
mod cuda_shim;
mod gtf;
mod output;
mod quant;
mod sam_bam;

use std::env;
use std::path::PathBuf;
use std::process;

use assemble::{assemble_loci, build_ref_loci, AssemblyConfig};
use cuda_shim::CudaBackend;
use gtf::load_gtf;
use output::write_outputs;
use quant::{active_simd_name, cufflinks_simd_select_mode, quantify_loci, QuantConfig, SIMD_AUTO, SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR};
use sam_bam::load_alignments;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

struct CliArgs {
    input: PathBuf,
    output_dir: PathBuf,
    threads: usize,
    gtf_quant: Option<PathBuf>,
    gtf_guide: Option<PathBuf>,
    frag_len_mean: f64,
    _frag_len_std: f64,
    min_isoform_frac: f64,
    pre_mrna_frac: f64,
    max_intron_len: u32,
    min_intron_len: u32,
    max_mle_iterations: u32,
    min_frags_per_transfrag: u32,
    overlap_radius: u32,
    max_bundle_length: u32,
    max_bundle_frags: usize,
    no_eff_len_corr: bool,
    no_len_corr: bool,
    multi_read_correct: bool,
    frag_bias_correct: Option<PathBuf>,
    label: String,
    quiet: bool,
    device: DeviceMode,
    gpu_index: i32,
    simd: i32,
}

fn print_usage() {
    eprintln!(
        "cufflinks-fast v0.2.0 (drop-in Cufflinks v2.2.1 compatible)\n\
Usage: cufflinks [options] <hits.sam|hits.bam>\n\n\
Options:\n\
  -o/--output-dir <dir>              output directory [default: ./]\n\
  -p/--num-threads <int>             number of threads [default: 1]\n\
  -G/--GTF <ref.gtf>                 quantify known reference transcripts\n\
  -g/--GTF-guide <ref.gtf>           reference-guided transcript assembly\n\
  -L/--label <prefix>                assembled transcript ID prefix [default: CUFF]\n\
  -m/--frag-len-mean <int>           average fragment length [default: 200]\n\
  -s/--frag-len-std-dev <int>        fragment length std dev [default: 80]\n\
  -F/--min-isoform-fraction <float>  suppress isoforms below fraction [default: 0.10]\n\
  -j/--pre-mrna-fraction <float>     pre-mRNA fraction threshold [default: 0.15]\n\
  -I/--max-intron-length <int>       max intron length [default: 300000]\n\
     --min-intron-length <int>       min intron length [default: 50]\n\
     --min-frags-per-transfrag <int> min fragments per new transfrag [default: 10]\n\
     --max-mle-iterations <int>      max EM iterations [default: 5000]\n\
     --overlap-radius <int>          max gap between transfrags [default: 50]\n\
     --max-bundle-length <int>       max bundle span [default: 3500000]\n\
     --max-bundle-frags <int>        max fragments per bundle [default: 500000]\n\
  -u/--multi-read-correct            rescue multi-mapped reads (2-pass EM)\n\
  -b/--frag-bias-correct <fasta>     validated; full hexamer model pending (warns)\n\
     --no-effective-length-correction\n\
     --no-length-correction\n\
  -q/--quiet                         quiet mode\n\
     --no-update-check               accepted for compatibility\n\
  -v/--version                       print version and exit\n\
  -h/--help                          print help and exit\n\n\
FastBio Options:\n\
     --device cpu|gpu|auto           execution device [default: cpu]\n\
     --gpu 0|1                       enable GPU (1) or CPU (0)\n\
     --simd auto|avx512|avx2|scalar  CPU SIMD backend [default: auto]"
    );
}

fn require_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    if *i >= args.len() {
        return Err(format!("missing value for {flag}"));
    }
    Ok(args[*i].clone())
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    if raw.is_empty() {
        return Err("missing input SAM/BAM file".to_string());
    }

    let mut input: Option<PathBuf> = None;
    let mut output_dir = PathBuf::from(".");
    let mut threads = 1usize;
    let mut gtf_quant = None;
    let mut gtf_guide = None;
    let mut frag_len_mean = 200.0f64;
    let mut frag_len_std = 80.0f64;
    let mut min_isoform_frac = 0.10f64;
    let mut pre_mrna_frac = 0.15f64;
    let mut max_intron_len = 300_000u32;
    let mut min_intron_len = 50u32;
    let mut max_mle_iterations = 5000u32;
    let mut min_frags_per_transfrag = 10u32;
    let mut overlap_radius = 50u32;
    let mut max_bundle_length = 3_500_000u32;
    let mut max_bundle_frags = 500_000usize;
    let mut no_eff_len_corr = false;
    let mut no_len_corr = false;
    let mut multi_read_correct = false;
    let mut frag_bias_correct: Option<PathBuf> = None;
    let mut label = "CUFF".to_string();
    let mut quiet = false;
    let mut device = DeviceMode::Cpu;
    let mut gpu_index = 0i32;
    let mut simd = SIMD_AUTO;

    let mut i = 0usize;
    while i < raw.len() {
        let arg = raw[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "-v" | "--version" => {
                println!("cufflinks v2.2.1 (cufflinks-fast 0.2.0)");
                return Ok(None);
            }
            "-o" | "--output-dir" => {
                output_dir = PathBuf::from(require_val(&raw, &mut i, arg)?);
            }
            "-p" | "--num-threads" => {
                let v = require_val(&raw, &mut i, arg)?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count: {v}"))?
                    .max(1);
            }
            "-G" | "--GTF" => {
                gtf_quant = Some(PathBuf::from(require_val(&raw, &mut i, arg)?));
            }
            "-g" | "--GTF-guide" => {
                gtf_guide = Some(PathBuf::from(require_val(&raw, &mut i, arg)?));
            }
            "-L" | "--label" => {
                label = require_val(&raw, &mut i, arg)?;
            }
            "-m" | "--frag-len-mean" => {
                let v = require_val(&raw, &mut i, arg)?;
                frag_len_mean = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid frag-len-mean: {v}"))?;
            }
            "-s" | "--frag-len-std-dev" => {
                let v = require_val(&raw, &mut i, arg)?;
                frag_len_std = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid frag-len-std-dev: {v}"))?;
            }
            "-F" | "--min-isoform-fraction" => {
                let v = require_val(&raw, &mut i, arg)?;
                min_isoform_frac = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid min-isoform-fraction: {v}"))?;
            }
            "-j" | "--pre-mrna-fraction" => {
                let v = require_val(&raw, &mut i, arg)?;
                pre_mrna_frac = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid pre-mrna-fraction: {v}"))?;
            }
            "-I" | "--max-intron-length" => {
                let v = require_val(&raw, &mut i, arg)?;
                max_intron_len = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid max-intron-length: {v}"))?;
            }
            "--min-intron-length" => {
                let v = require_val(&raw, &mut i, arg)?;
                min_intron_len = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid min-intron-length: {v}"))?;
            }
            "--max-mle-iterations" => {
                let v = require_val(&raw, &mut i, arg)?;
                max_mle_iterations = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid max-mle-iterations: {v}"))?;
            }
            "--min-frags-per-transfrag" => {
                let v = require_val(&raw, &mut i, arg)?;
                min_frags_per_transfrag = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid min-frags-per-transfrag: {v}"))?;
            }
            "--overlap-radius" => {
                let v = require_val(&raw, &mut i, arg)?;
                overlap_radius = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid overlap-radius: {v}"))?;
            }
            "--max-bundle-length" => {
                let v = require_val(&raw, &mut i, arg)?;
                max_bundle_length = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid max-bundle-length: {v}"))?;
            }
            "--max-bundle-frags" => {
                let v = require_val(&raw, &mut i, arg)?;
                max_bundle_frags = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid max-bundle-frags: {v}"))?;
            }
            "--no-effective-length-correction" => no_eff_len_corr = true,
            "--no-length-correction" => no_len_corr = true,
            "-u" | "--multi-read-correct" => multi_read_correct = true,
            "-b" | "--frag-bias-correct" => {
                frag_bias_correct = Some(PathBuf::from(require_val(&raw, &mut i, arg)?));
            }
            "-q" | "--quiet" => quiet = true,
            "--verbose" | "--no-update-check" | "--compatible-hits-norm" | "--total-hits-norm"
            | "--no-faux-reads" => {}
            "--library-type" | "--library-norm-method" | "--seed" | "-M" | "--mask-file"
            | "-a" | "--junc-alpha" | "-A"
            | "--small-anchor-fraction" | "--overhang-tolerance" | "--3-overhang-tolerance"
            | "--intron-overhang-tolerance" | "--max-frag-multihits" => {
                let _ = require_val(&raw, &mut i, arg)?;
            }
            "--device" => {
                let v = require_val(&raw, &mut i, arg)?;
                device = match v.as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device value: {v}")),
                };
            }
            "--gpu" => {
                let v = require_val(&raw, &mut i, arg)?;
                match v.as_str() {
                    "0" => device = DeviceMode::Cpu,
                    "1" => {
                        device = DeviceMode::Gpu;
                        gpu_index = 0;
                    }
                    _ => return Err(format!("invalid --gpu value: {v} (expected 0 or 1)")),
                }
            }
            "--simd" => {
                let v = require_val(&raw, &mut i, arg)?;
                simd = match v.as_str() {
                    "auto" => SIMD_AUTO,
                    "scalar" => SIMD_SCALAR,
                    "avx2" => SIMD_AVX2,
                    "avx512" => SIMD_AVX512,
                    _ => return Err(format!("invalid --simd value: {v}")),
                };
            }
            other if other.starts_with('-') => {
                return Err(format!("unrecognized option: {other}"));
            }
            pos => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument: {pos}"));
                }
                input = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| "missing input SAM/BAM file".to_string())?;
    Ok(Some(CliArgs {
        input,
        output_dir,
        threads,
        gtf_quant,
        gtf_guide,
        frag_len_mean,
        _frag_len_std: frag_len_std,
        min_isoform_frac,
        pre_mrna_frac,
        max_intron_len,
        min_intron_len,
        max_mle_iterations,
        min_frags_per_transfrag,
        overlap_radius,
        max_bundle_length,
        max_bundle_frags,
        no_eff_len_corr,
        no_len_corr,
        multi_read_correct,
        frag_bias_correct,
        label,
        quiet,
        device,
        gpu_index,
        simd,
    }))
}

fn run(args: CliArgs) -> Result<(), String> {
    if !args.input.exists() {
        return Err(format!("input file not found: {}", args.input.display()));
    }

    if let Some(ref fa) = args.frag_bias_correct {
        if !fa.exists() {
            return Err(format!(
                "fragment bias correction FASTA not found: {}",
                fa.display()
            ));
        }
        eprintln!(
            "[cufflinks-fast] warning: -b/--frag-bias-correct ({}) validated, but full Roberts et al. sequence bias modeling is not yet implemented in v0.2.0; proceeding with uniform fragment sampling",
            fa.display()
        );
    }

    if args.multi_read_correct && !args.quiet {
        eprintln!("[cufflinks-fast] multi-read rescue (-u/--multi-read-correct) enabled");
    }

    unsafe {
        cufflinks_simd_select_mode(args.simd);
    }

    // ONLY touch CUDA dlopen when --device gpu or --device auto is requested!
    let cuda_backend = match args.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            let b = CudaBackend::try_load(args.gpu_index)
                .map_err(|e| format!("GPU requested but unavailable: {e}"))?;
            if !args.quiet {
                eprintln!(
                    "[cufflinks-fast] GPU active: {} ({} sm_{}{})",
                    b.device_name, b.flavor, b.cc_major, b.cc_minor
                );
            }
            Some(b)
        }
        DeviceMode::Auto => match CudaBackend::try_load(args.gpu_index) {
            Ok(b) => {
                if !args.quiet {
                    eprintln!(
                        "[cufflinks-fast] GPU auto-selected: {} ({} sm_{}{})",
                        b.device_name, b.flavor, b.cc_major, b.cc_minor
                    );
                }
                Some(b)
            }
            Err(_) => None,
        },
    };

    if !args.quiet && cuda_backend.is_none() {
        eprintln!(
            "[cufflinks-fast] CPU SIMD active: {} (threads={})",
            active_simd_name(),
            args.threads
        );
    }

    let store = load_alignments(&args.input, args.min_intron_len, args.max_intron_len)
        .map_err(|e| format!("failed to read alignments {}: {e}", args.input.display()))?;

    let is_ref_quant = args.gtf_quant.is_some();
    let loci = if let Some(ref gpath) = args.gtf_quant {
        let refs = load_gtf(gpath)
            .map_err(|e| format!("failed to read GTF {}: {e}", gpath.display()))?;
        build_ref_loci(&store, &refs, args.overlap_radius)
    } else if let Some(ref gpath) = args.gtf_guide {
        let refs = load_gtf(gpath)
            .map_err(|e| format!("failed to read guide GTF {}: {e}", gpath.display()))?;
        let acfg = AssemblyConfig {
            label: &args.label,
            overlap_radius: args.overlap_radius,
            min_frags_per_transfrag: args.min_frags_per_transfrag,
            min_isoform_frac: args.min_isoform_frac,
            pre_mrna_frac: args.pre_mrna_frac,
            max_bundle_length: args.max_bundle_length,
            max_bundle_frags: args.max_bundle_frags,
        };
        assemble_loci(&store, Some(&refs), &acfg)
    } else {
        let acfg = AssemblyConfig {
            label: &args.label,
            overlap_radius: args.overlap_radius,
            min_frags_per_transfrag: args.min_frags_per_transfrag,
            min_isoform_frac: args.min_isoform_frac,
            pre_mrna_frac: args.pre_mrna_frac,
            max_bundle_length: args.max_bundle_length,
            max_bundle_frags: args.max_bundle_frags,
        };
        assemble_loci(&store, None, &acfg)
    };

    // Note: SAM TLEN spans genomic introns for spliced RNA-seq pairs, so use the
    // configured transcript fragment length mean (default 200 bp) matching Cufflinks.
    let eff_frag_mean = args.frag_len_mean;
    let qcfg = QuantConfig {
        threads: args.threads,
        frag_len_mean: eff_frag_mean,
        frag_len_std: args._frag_len_std,
        max_mle_iterations: args.max_mle_iterations,
        tol: 1e-10,
        min_isoform_frac: args.min_isoform_frac,
        no_effective_length_correction: args.no_eff_len_corr,
        no_length_correction: args.no_len_corr,
        multi_read_correct: args.multi_read_correct,
        filter_minor_isoforms: !is_ref_quant,
    };

    let results = quantify_loci(&store, &loci, &qcfg, cuda_backend.as_ref());
    write_outputs(&args.output_dir, &results)
        .map_err(|e| format!("failed to write outputs to {}: {e}", args.output_dir.display()))?;

    if !args.quiet {
        eprintln!(
            "[cufflinks-fast] processed {} alignments -> {} loci -> {} transcripts",
            store.total_mapped_reads,
            loci.len(),
            results.len()
        );
    }
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => return,
        Err(e) => {
            eprintln!("cufflinks-fast: error: {e}");
            process::exit(2);
        }
    };
    if let Err(e) = run(args) {
        eprintln!("cufflinks-fast: error: {e}");
        process::exit(1);
    }
}
