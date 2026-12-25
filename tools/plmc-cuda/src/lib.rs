//! `plmc-cuda`: Pure Rust + C + CUDA exact-parity rewrite of PLMC.

pub mod cpu_engine;
pub mod cuda_engine;
pub mod lbfgs;
pub mod msa;
pub mod output;
pub mod twister;

use anyhow::{bail, Result};
use cpu_engine::{
    count_pair_marginals_cpu, cpu_isa_name, reweight_counts_cpu, reweight_fast_cpu,
    run_sgd_fast_cpu, CpuBackendF32, CpuBackendF64,
};
use cuda_engine::{
    count_pair_marginals_cuda, load_working_cuda_lib, probe_cuda, reweight_counts_cuda,
    CudaBackend, PLMC_PREC_FP16, PLMC_PREC_FP32, PLMC_PREC_FP64, PLMC_PREC_TF32,
};
use lbfgs::{compute_zero_apc_priors, run_lbfgs, LbfgsParams, LbfgsSummary};
use msa::{
    build_seq_transposed, count_single_marginals, init_params, read_msa, Alignment, ReadOptions,
    CODES_AA,
};
use output::{write_coupling_scores, write_params_full, OutputMeta};
use std::path::PathBuf;
use std::time::Instant;
use twister::Mt19937;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePref {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Fp64,
    Fp32,
    Tf32,
    Fp16,
}

#[derive(Debug, Clone)]
pub struct PlmcOptions {
    pub align_file: PathBuf,
    pub output_file: Option<PathBuf>,
    pub couplings_file: Option<PathBuf>,
    pub alphabet: String,
    pub is_default_aa: bool,
    pub target: Option<String>,
    pub gap_reduce: bool,
    pub force_a3m: bool,
    pub lambda_h: f64,
    pub lambda_e: f64,
    pub lambda_group: f64,
    pub theta: f64,
    pub scale: f64,
    pub max_iter: usize,
    pub zero_apc: bool,
    pub fast_mode: bool,
    pub n_threads: Option<usize>,
    pub device: DevicePref,
    pub gpu_id: i32,
    pub precision: Precision,
    pub quiet: bool,
}

impl Default for PlmcOptions {
    fn default() -> Self {
        Self {
            align_file: PathBuf::new(),
            output_file: None,
            couplings_file: None,
            alphabet: CODES_AA.to_string(),
            is_default_aa: true,
            target: None,
            gap_reduce: false,
            force_a3m: false,
            lambda_h: 0.01,
            lambda_e: 100.0,
            lambda_group: 0.0,
            theta: 0.20,
            scale: 1.0,
            max_iter: 0,
            zero_apc: false,
            fast_mode: false,
            n_threads: None,
            device: DevicePref::Auto,
            gpu_id: 0,
            precision: Precision::Fp64,
            quiet: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub backend_used: String,
    pub n_seqs: usize,
    pub n_sites: usize,
    pub n_codes: usize,
    pub n_eff: f64,
    pub summary: Option<LbfgsSummary>,
    pub x: Vec<f64>,
    pub ali: Alignment,
    pub reweight_s: f64,
    pub marginals_s: f64,
    pub infer_s: f64,
    pub total_s: f64,
}

pub fn format_device_info(gpu_id: i32) -> String {
    let cpu_isa = cpu_isa_name();
    let n_cpus = rayon::current_num_threads();
    let gpu_line = match probe_cuda(gpu_id) {
        Some(info) => format!(
            "CUDA available: {} (sm_{}{}, {:.2} GiB VRAM, lib={})",
            info.name,
            info.sm_major,
            info.sm_minor,
            (info.vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            info.lib_path.display()
        ),
        None => "CUDA unavailable (will fall back to multithreaded SIMD CPU)".to_string(),
    };
    format!(
        "plmc-cuda v{}\nCPU ISA: {} ({} threads)\n{}",
        env!("CARGO_PKG_VERSION"),
        cpu_isa,
        n_cpus,
        gpu_line
    )
}

pub fn run_plmc(opts: &PlmcOptions) -> Result<RunResult> {
    let t_total = Instant::now();
    let mut rng = Mt19937::new(42);

    // Resolve CUDA vs CPU backend
    let cuda_loaded = match opts.device {
        DevicePref::Cpu => None,
        DevicePref::Auto => load_working_cuda_lib(opts.gpu_id).ok(),
        DevicePref::Cuda => Some(load_working_cuda_lib(opts.gpu_id)?),
    };

    let prec_str = match opts.precision {
        Precision::Fp64 => "fp64",
        Precision::Fp32 => "fp32",
        Precision::Tf32 => "tf32",
        Precision::Fp16 => "fp16",
    };
    let backend_used = match &cuda_loaded {
        Some((_, info)) => format!(
            "cuda:{} ({}, sm_{}{}, {})",
            info.device_id, info.name, info.sm_major, info.sm_minor, prec_str
        ),
        None => format!(
            "cpu ({}, {}t, {})",
            cpu_isa_name(),
            rayon::current_num_threads(),
            prec_str
        ),
    };
    if !opts.quiet {
        eprintln!("plmc-cuda backend: {}", backend_used);
    }

    // 1. Read MSA
    let read_opts = ReadOptions {
        alphabet: &opts.alphabet,
        is_default_aa: opts.is_default_aa,
        target: opts.target.as_deref(),
        gap_reduce: opts.gap_reduce,
        force_a3m: opts.force_a3m,
        quiet: opts.quiet,
    };
    let mut ali = read_msa(&opts.align_file, &read_opts)?;

    // 2. Sequence reweighting
    let t_rw = Instant::now();
    if opts.theta >= 0.0 && opts.theta <= 1.0 {
        if opts.fast_mode && 100 < ali.n_seqs {
            let counts = reweight_fast_cpu(&ali, opts.theta, 100, &mut rng, opts.quiet);
            for (w, &c) in ali.weights.iter_mut().zip(counts.iter()).take(ali.n_seqs) {
                *w = opts.scale / c;
            }
        } else {
            let counts = if let Some((ref lib, _)) = cuda_loaded {
                reweight_counts_cuda(lib, opts.gpu_id, &ali, opts.theta)?
            } else {
                reweight_counts_cpu(&ali, opts.theta)
            };
            for (w, &c) in ali.weights.iter_mut().zip(counts.iter()).take(ali.n_seqs) {
                *w = opts.scale / (c as f64);
            }
        }
    } else {
        for w in &mut ali.weights {
            *w = opts.scale;
        }
    }
    ali.n_eff = ali.weights.iter().sum();
    let reweight_s = t_rw.elapsed().as_secs_f64();

    if !opts.quiet {
        if opts.theta >= 0.0 && opts.theta <= 1.0 {
            eprintln!(
                "Effective number of samples: {:.1}\t({:.0}% identical neighborhood = {:.3} samples)",
                ali.n_eff,
                100.0 * (1.0 - opts.theta),
                opts.scale
            );
        } else {
            eprintln!(
                "Theta not between 0 and 1, no sequence reweighting applied (N = {:.2})",
                ali.n_eff
            );
        }
    }

    // 3. Single-site marginals (always needed) + pairwise marginals (ONLY when -o is requested!)
    let t_marg = Instant::now();
    count_single_marginals(&mut ali, opts.gap_reduce);
    let seq_t = build_seq_transposed(&ali, opts.gap_reduce);

    if opts.output_file.is_some() {
        let fij = if let Some((ref lib, _)) = cuda_loaded {
            if ali.n_codes <= 70 {
                count_pair_marginals_cuda(
                    lib,
                    opts.gpu_id,
                    &seq_t,
                    &ali.weights,
                    ali.n_eff,
                    ali.n_sites,
                    ali.n_seqs,
                    ali.n_codes,
                    opts.gap_reduce,
                )?
            } else {
                count_pair_marginals_cpu(
                    &seq_t,
                    &ali.weights,
                    ali.n_eff,
                    ali.n_sites,
                    ali.n_seqs,
                    ali.n_codes,
                    opts.gap_reduce,
                )
            }
        } else {
            count_pair_marginals_cpu(
                &seq_t,
                &ali.weights,
                ali.n_eff,
                ali.n_sites,
                ali.n_seqs,
                ali.n_codes,
                opts.gap_reduce,
            )
        };
        ali.fij = Some(fij);
    }
    let marginals_s = t_marg.elapsed().as_secs_f64();

    // 4. Parameter initialization + MAP inference
    let t_inf = Instant::now();
    let l = ali.n_sites;
    let q = ali.n_codes;
    let n_pairs = l * (l - 1) / 2;
    let lambda_h = vec![opts.lambda_h; l];
    let mut lambda_e = vec![opts.lambda_e; n_pairs];
    let mut x = init_params(&ali, opts.zero_apc);

    let lbfgs_params = LbfgsParams {
        max_iterations: opts.max_iter,
        quiet: opts.quiet,
        ..LbfgsParams::default()
    };

    if opts.zero_apc && !opts.quiet {
        eprintln!("Estimating coupling hyperparameters le = 1/2 inverse variance");
    }
    let initial_zero_apc_pass = if opts.zero_apc { 1 } else { 0 };
    let mut final_summary: Option<LbfgsSummary> = None;

    if opts.fast_mode {
        // Exact PLMC --fast SGD mode
        let _ = run_sgd_fast_cpu(
            &ali,
            &seq_t,
            opts.gap_reduce,
            &mut x,
            &lambda_h,
            &lambda_e,
            opts.lambda_group,
            initial_zero_apc_pass,
            opts.max_iter,
            2048,
            &mut rng,
            opts.quiet,
        );
        if opts.zero_apc {
            compute_zero_apc_priors(l, q, &x, &mut lambda_e, opts.quiet);
            for v in &mut x[l * q..] {
                *v = 0.0;
            }
            let mut backend = CpuBackendF64::new(
                l,
                ali.n_seqs,
                q,
                opts.gap_reduce,
                seq_t,
                ali.weights.clone(),
                lambda_h,
                lambda_e,
                opts.lambda_group,
                2,
                &x,
            );
            final_summary = Some(run_lbfgs(&mut backend, &lbfgs_params, t_inf)?);
            x = backend.slots[0].clone();
        }
    } else if let Some((lib, _)) = cuda_loaded {
        let cuda_prec = match opts.precision {
            Precision::Fp64 => PLMC_PREC_FP64,
            Precision::Fp32 => PLMC_PREC_FP32,
            Precision::Tf32 => PLMC_PREC_TF32,
            Precision::Fp16 => PLMC_PREC_FP16,
        };
        let mut backend = CudaBackend::new(
            lib,
            opts.gpu_id,
            l,
            ali.n_seqs,
            q,
            opts.gap_reduce,
            cuda_prec,
            &seq_t,
            &ali.weights,
            &lambda_h,
            &lambda_e,
            opts.lambda_group,
            initial_zero_apc_pass,
            &x,
        )?;
        let summary1 = run_lbfgs(&mut backend, &lbfgs_params, t_inf)?;
        x = backend.download_x()?;
        if opts.zero_apc {
            compute_zero_apc_priors(l, q, &x, &mut lambda_e, opts.quiet);
            for v in &mut x[l * q..] {
                *v = 0.0;
            }
            backend.update_lambdas(&lambda_h, &lambda_e, 2)?;
            backend.upload_x(&x)?;
            let summary2 = run_lbfgs(&mut backend, &lbfgs_params, t_inf)?;
            x = backend.download_x()?;
            final_summary = Some(summary2);
        } else {
            final_summary = Some(summary1);
        }
    } else {
        match opts.precision {
            Precision::Fp64 => {
                let mut backend = CpuBackendF64::new(
                    l,
                    ali.n_seqs,
                    q,
                    opts.gap_reduce,
                    seq_t,
                    ali.weights.clone(),
                    lambda_h.clone(),
                    lambda_e.clone(),
                    opts.lambda_group,
                    initial_zero_apc_pass,
                    &x,
                );
                let summary1 = run_lbfgs(&mut backend, &lbfgs_params, t_inf)?;
                x = backend.slots[0].clone();
                if opts.zero_apc {
                    compute_zero_apc_priors(l, q, &x, &mut lambda_e, opts.quiet);
                    for v in &mut x[l * q..] {
                        *v = 0.0;
                    }
                    backend.lambda_e = lambda_e;
                    backend.zero_apc_pass = 2;
                    backend.slots[0].copy_from_slice(&x);
                    let summary2 = run_lbfgs(&mut backend, &lbfgs_params, t_inf)?;
                    x = backend.slots[0].clone();
                    final_summary = Some(summary2);
                } else {
                    final_summary = Some(summary1);
                }
            }
            Precision::Fp32 | Precision::Tf32 | Precision::Fp16 => {
                let mut backend = CpuBackendF32::new(
                    l,
                    ali.n_seqs,
                    q,
                    opts.gap_reduce,
                    seq_t,
                    &ali.weights,
                    lambda_h.clone(),
                    lambda_e.clone(),
                    opts.lambda_group,
                    initial_zero_apc_pass,
                    &x,
                );
                let summary1 = run_lbfgs(&mut backend, &lbfgs_params, t_inf)?;
                x = backend.download_x();
                if opts.zero_apc {
                    compute_zero_apc_priors(l, q, &x, &mut lambda_e, opts.quiet);
                    for v in &mut x[l * q..] {
                        *v = 0.0;
                    }
                    backend.lambda_e = lambda_e;
                    backend.zero_apc_pass = 2;
                    backend.upload_x(&x);
                    let summary2 = run_lbfgs(&mut backend, &lbfgs_params, t_inf)?;
                    x = backend.download_x();
                    final_summary = Some(summary2);
                } else {
                    final_summary = Some(summary1);
                }
            }
        }
    }
    let infer_s = t_inf.elapsed().as_secs_f64();

    // 5. Write outputs
    if let Some(ref out_path) = opts.output_file {
        let meta = OutputMeta {
            max_iter: opts.max_iter as i32,
            theta: opts.theta,
            scale: opts.scale,
            lambda_h: opts.lambda_h,
            lambda_e: opts.lambda_e,
            lambda_group: opts.lambda_group,
            gap_reduce: opts.gap_reduce,
            zero_apc: opts.zero_apc,
        };
        write_params_full(out_path, &x, &ali, &meta)?;
    }
    if let Some(ref coup_path) = opts.couplings_file {
        write_coupling_scores(coup_path, &x, &ali, opts.zero_apc)?;
    }

    let total_s = t_total.elapsed().as_secs_f64();
    if std::env::var("PLMC_PROFILE").ok().as_deref() == Some("1") {
        let io_write_s = (total_s - reweight_s - marginals_s - infer_s).max(0.0);
        let (iters, evals) = final_summary
            .map(|s| (s.iterations, s.evaluations))
            .unwrap_or((0, 0));
        eprintln!(
            "PROFILE [{}] L={} N={} q={} iters={} evals={} | reweight={:.4}s marginals={:.4}s infer={:.4}s ({:.3} ms/eval) io+init={:.4}s total={:.4}s",
            backend_used,
            ali.n_sites,
            ali.n_seqs,
            ali.n_codes,
            iters,
            evals,
            reweight_s,
            marginals_s,
            infer_s,
            if evals > 0 { 1000.0 * infer_s / (evals as f64) } else { 0.0 },
            io_write_s,
            total_s
        );
    }
    if opts.output_file.is_none() && opts.couplings_file.is_none() && opts.align_file.as_os_str().is_empty() {
        bail!("No alignment file provided");
    }

    Ok(RunResult {
        backend_used,
        n_seqs: ali.n_seqs,
        n_sites: ali.n_sites,
        n_codes: ali.n_codes,
        n_eff: ali.n_eff,
        summary: final_summary,
        x,
        ali,
        reweight_s,
        marginals_s,
        infer_s,
        total_s,
    })
}
