//! ccmpred-fast: Clean-room pure-Rust + C11 AVX-512/AVX2 SIMD + optional dual
//! CUDA 13/12 acceleration of CCMpred (pseudolikelihood maximization protein
//! coevolutionary contact prediction).

mod ffi;
mod gpu;
mod gzip;
mod io;
mod msa;

use std::env;
use std::process;

const VERSION: &str = "0.1.0";

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

struct CliOpts {
    input_path: String,
    output_path: String,
    device_mode: DeviceMode,
    device_id: i32,
    threads: i32,
    max_iter: i32,
    epsilon: f64,
    last_k: i32,
    init_file: Option<String>,
    raw_file: Option<String>,
    id_thresh: f64,
    lfactor: f64,
    no_apc: bool,
    renorm: bool,
    simd_mode: i32,
    quiet: bool,
}

fn print_help(prog: &str) {
    println!(
        "Usage: {prog} [options] input.aln output.mat

ccmpred-fast v{VERSION} — Clean-room SIMD + optional CUDA acceleration of CCMpred
Input alignment auto-detects .aln (PSICOV), .a3m/.a2m, .fa/.fas/.fasta, and .gz.

Options:
\t-d DEVICE \tCalculate on CUDA device number DEVICE (set to -1 to use CPU) [default: CPU]
\t-t THREADS\tCalculate using THREADS threads on the CPU (disables CUDA unless --device gpu) [default: 1]
\t-n NUMITER\tCompute a maximum of NUMITER iterations [default: 50]
\t-e EPSILON\tSet convergence criterion for minimum decrease in the last K iterations to EPSILON [default: 0.01]
\t-k LASTK  \tSet K parameter for convergence criterion to LASTK [default: 5]

\t-i INIFILE\tRead initial weights from INIFILE
\t-r RAWFILE\tStore raw prediction matrix in RAWFILE

\t-w IDTHRES\tSet sequence reweighting identity threshold to IDTHRES [default: 0.8]
\t-l LFACTOR\tSet pairwise regularization coefficients to LFACTOR * (L-1) [default: 0.2]
\t-A        \tDisable average product correction (APC)
\t-R        \tRe-normalize output matrix to [0,1]
\t-q        \tSuppress progress output
\t-h        \tDisplay help
\t-V        \tDisplay version

FastBio extensions:
\t--device cpu|gpu|auto      Execution backend [default: cpu]
\t--gpu 0|1                  Shortcut for --device cpu (0) or --device gpu (1)
\t--simd auto|avx512|avx2|scalar  CPU SIMD kernel override [default: auto]"
    );
}

fn next_val(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("Option '{}' requires an argument", flag))
}

fn parse_i32(s: &str, flag: &str) -> Result<i32, String> {
    s.parse::<i32>()
        .map_err(|_| format!("Invalid integer '{}' for option '{}'", s, flag))
}

fn parse_f64(s: &str, flag: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|_| format!("Invalid floating-point value '{}' for option '{}'", s, flag))?;
    if !v.is_finite() {
        return Err(format!("Non-finite value '{}' for option '{}'", s, flag));
    }
    Ok(v)
}

fn parse_args() -> Result<Option<CliOpts>, String> {
    let args: Vec<String> = env::args().collect();
    let prog = args.first().map(|s| s.as_str()).unwrap_or("ccmpred-fast");
    if args.len() <= 1 {
        print_help(prog);
        return Err("Missing required arguments: input.aln output.mat".to_string());
    }

    let mut device_mode = DeviceMode::Cpu;
    let mut explicit_device_flag = false;
    let mut device_id: i32 = 0;
    let mut threads: i32 = 1;
    let mut max_iter: i32 = 50;
    let mut epsilon: f64 = 0.01;
    let mut last_k: i32 = 5;
    let mut init_file: Option<String> = None;
    let mut raw_file: Option<String> = None;
    let mut id_thresh: f64 = 0.8;
    let mut lfactor: f64 = 0.2;
    let mut no_apc = false;
    let mut renorm = false;
    let mut simd_mode = ffi::SIMD_AUTO;
    let mut quiet = false;
    let mut positionals: Vec<String> = Vec::new();
    let mut end_of_opts = false;

    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        if !end_of_opts && a == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        if !end_of_opts && a.starts_with('-') && a.len() > 1 {
            if a == "-h" || a == "--help" {
                print_help(prog);
                return Ok(None);
            } else if a == "-V" || a == "--version" {
                println!("ccmpred-fast {}", VERSION);
                return Ok(None);
            } else if a == "-A" {
                no_apc = true;
            } else if a == "-R" {
                renorm = true;
            } else if a == "-q" || a == "--quiet" {
                quiet = true;
            } else if a == "-d" {
                let v = parse_i32(&next_val(&args, &mut i, "-d")?, "-d")?;
                if v < -1 {
                    return Err(format!("Invalid device id {} for -d (must be >= -1)", v));
                }
                if v == -1 {
                    device_mode = DeviceMode::Cpu;
                } else {
                    device_id = v;
                    device_mode = DeviceMode::Gpu;
                    explicit_device_flag = true;
                }
            } else if a == "-t" {
                let v = parse_i32(&next_val(&args, &mut i, "-t")?, "-t")?;
                if v < 1 {
                    return Err(format!("Invalid thread count {} for -t (must be >= 1)", v));
                }
                threads = v;
                if !explicit_device_flag {
                    device_mode = DeviceMode::Cpu;
                }
            } else if a == "-n" {
                let v = parse_i32(&next_val(&args, &mut i, "-n")?, "-n")?;
                if v < 0 {
                    return Err(format!("Invalid NUMITER {} for -n (must be >= 0)", v));
                }
                max_iter = v;
            } else if a == "-e" {
                let v = parse_f64(&next_val(&args, &mut i, "-e")?, "-e")?;
                if v < 0.0 {
                    return Err(format!("Invalid EPSILON {} for -e (must be >= 0)", v));
                }
                epsilon = v;
            } else if a == "-k" {
                let v = parse_i32(&next_val(&args, &mut i, "-k")?, "-k")?;
                if v < 1 {
                    return Err(format!("Invalid LASTK {} for -k (must be >= 1)", v));
                }
                last_k = v;
            } else if a == "-i" {
                init_file = Some(next_val(&args, &mut i, "-i")?);
            } else if a == "-r" {
                raw_file = Some(next_val(&args, &mut i, "-r")?);
            } else if a == "-w" {
                let v = parse_f64(&next_val(&args, &mut i, "-w")?, "-w")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err(format!("Invalid IDTHRES {} for -w (must be in [0, 1])", v));
                }
                id_thresh = v;
            } else if a == "-l" {
                let v = parse_f64(&next_val(&args, &mut i, "-l")?, "-l")?;
                if v < 0.0 {
                    return Err(format!("Invalid LFACTOR {} for -l (must be >= 0)", v));
                }
                lfactor = v;
            } else if a == "--device" || a.starts_with("--device=") {
                let val = if let Some(rest) = a.strip_prefix("--device=") {
                    rest.to_string()
                } else {
                    next_val(&args, &mut i, "--device")?
                };
                match val.to_ascii_lowercase().as_str() {
                    "cpu" => {
                        device_mode = DeviceMode::Cpu;
                        explicit_device_flag = true;
                    }
                    "gpu" | "cuda" => {
                        device_mode = DeviceMode::Gpu;
                        explicit_device_flag = true;
                    }
                    "auto" => {
                        device_mode = DeviceMode::Auto;
                        explicit_device_flag = true;
                    }
                    _ => return Err(format!("Invalid --device '{}' (expected cpu|gpu|auto)", val)),
                }
            } else if a == "--gpu" || a.starts_with("--gpu=") {
                let val = if let Some(rest) = a.strip_prefix("--gpu=") {
                    rest.to_string()
                } else {
                    next_val(&args, &mut i, "--gpu")?
                };
                match val.as_str() {
                    "0" | "false" | "off" => {
                        device_mode = DeviceMode::Cpu;
                        explicit_device_flag = true;
                    }
                    "1" | "true" | "on" => {
                        device_mode = DeviceMode::Gpu;
                        explicit_device_flag = true;
                    }
                    _ => return Err(format!("Invalid --gpu '{}' (expected 0 or 1)", val)),
                }
            } else if a == "--simd" || a.starts_with("--simd=") {
                let val = if let Some(rest) = a.strip_prefix("--simd=") {
                    rest.to_string()
                } else {
                    next_val(&args, &mut i, "--simd")?
                };
                simd_mode = match val.to_ascii_lowercase().as_str() {
                    "auto" => ffi::SIMD_AUTO,
                    "scalar" => ffi::SIMD_SCALAR,
                    "avx2" => ffi::SIMD_AVX2,
                    "avx512" | "avx-512" => ffi::SIMD_AVX512,
                    _ => {
                        return Err(format!(
                            "Invalid --simd '{}' (expected auto|avx512|avx2|scalar)",
                            val
                        ))
                    }
                };
            } else {
                return Err(format!("Unknown option '{}'", a));
            }
        } else {
            positionals.push(a.clone());
        }
        i += 1;
    }

    if positionals.len() != 2 {
        return Err(format!(
            "Expected exactly 2 positional arguments (input.aln output.mat), got {}",
            positionals.len()
        ));
    }

    Ok(Some(CliOpts {
        input_path: positionals[0].clone(),
        output_path: positionals[1].clone(),
        device_mode,
        device_id,
        threads,
        max_iter,
        epsilon,
        last_k,
        init_file,
        raw_file,
        id_thresh,
        lfactor,
        no_apc,
        renorm,
        simd_mode,
        quiet,
    }))
}

fn run(opts: CliOpts) -> Result<(), String> {
    let aln = msa::load_msa(&opts.input_path)?;
    let nrow = aln.nrow;
    let ncol = aln.ncol;
    let n_pairs = ncol * (ncol - 1) / 2;

    let (mut v_io, mut e_u_io, has_init) = if let Some(ref ini) = opts.init_file {
        let (v, e) = io::read_init_model(ini, ncol)?;
        (v, e, 1)
    } else {
        (vec![0.0f32; ncol * 20], vec![0.0f32; n_pairs * 441], 0)
    };
    let mut mat_out = vec![0.0f64; ncol * ncol];

    // CRITICAL FASTBIO POLICY:
    // On default `--device cpu`, NEVER call `gpu::GpuEngine::open()` so zero
    // CUDA/NVIDIA libraries are dlopened and 0 MiB VRAM is allocated.
    let mut used_gpu = false;
    match opts.device_mode {
        DeviceMode::Cpu => {}
        DeviceMode::Gpu => {
            let eng = gpu::GpuEngine::open(opts.device_id)
                .map_err(|e| format!("GPU requested but unavailable: {}", e))?;
            if !opts.quiet {
                eprintln!("Using CUDA device {}: {}", opts.device_id, eng.desc);
            }
            let cparams = gpu::CcmCudaParams {
                nrow: nrow as i32,
                ncol: ncol as i32,
                device_id: opts.device_id,
                max_iter: opts.max_iter,
                last_k: opts.last_k,
                no_apc: if opts.no_apc { 1 } else { 0 },
                renorm: if opts.renorm { 1 } else { 0 },
                has_init,
                quiet: if opts.quiet { 1 } else { 0 },
                id_thresh: opts.id_thresh,
                lfactor: opts.lfactor,
                epsilon: opts.epsilon,
                lambda_v: 0.01,
            };
            let st = eng.run(&aln.seqs, &cparams, &mut v_io, &mut e_u_io, &mut mat_out)?;
            if !opts.quiet {
                eprintln!(
                    "Reweighted {} sequences (L={}) with threshold {} to Beff={:.4} (mean={:.6}, min={:.6}, max={:.4})",
                    nrow, ncol, opts.id_thresh, st.b_eff, st.w_mean, st.w_min, st.w_max
                );
                eprintln!(
                    "Done in {} iters ({} evals), Final fx = {:.6}, xnorm = {:.6}",
                    st.iters, st.evals, st.final_fx, st.x_norm
                );
            }
            used_gpu = true;
        }
        DeviceMode::Auto => match gpu::GpuEngine::open(opts.device_id) {
            Ok(eng) => {
                if !opts.quiet {
                    eprintln!("Auto-selected CUDA device {}: {}", opts.device_id, eng.desc);
                }
                let cparams = gpu::CcmCudaParams {
                    nrow: nrow as i32,
                    ncol: ncol as i32,
                    device_id: opts.device_id,
                    max_iter: opts.max_iter,
                    last_k: opts.last_k,
                    no_apc: if opts.no_apc { 1 } else { 0 },
                    renorm: if opts.renorm { 1 } else { 0 },
                    has_init,
                    quiet: if opts.quiet { 1 } else { 0 },
                    id_thresh: opts.id_thresh,
                    lfactor: opts.lfactor,
                    epsilon: opts.epsilon,
                    lambda_v: 0.01,
                };
                let st = eng.run(&aln.seqs, &cparams, &mut v_io, &mut e_u_io, &mut mat_out)?;
                if !opts.quiet {
                    eprintln!(
                        "Reweighted {} sequences (L={}) with threshold {} to Beff={:.4} (mean={:.6}, min={:.6}, max={:.4})",
                        nrow, ncol, opts.id_thresh, st.b_eff, st.w_mean, st.w_min, st.w_max
                    );
                    eprintln!(
                        "Done in {} iters ({} evals), Final fx = {:.6}, xnorm = {:.6}",
                        st.iters, st.evals, st.final_fx, st.x_norm
                    );
                }
                used_gpu = true;
            }
            Err(_) => {
                // Seamless fallback to pure CPU
            }
        },
    }

    if !used_gpu {
        let params = ffi::CcmParams {
            nrow: nrow as i32,
            ncol: ncol as i32,
            threads: opts.threads,
            max_iter: opts.max_iter,
            last_k: opts.last_k,
            no_apc: if opts.no_apc { 1 } else { 0 },
            renorm: if opts.renorm { 1 } else { 0 },
            simd_mode: opts.simd_mode,
            has_init,
            quiet: if opts.quiet { 1 } else { 0 },
            id_thresh: opts.id_thresh,
            lfactor: opts.lfactor,
            epsilon: opts.epsilon,
            lambda_v: 0.01,
        };
        let st = ffi::run_cpu(&aln.seqs, &params, &mut v_io, &mut e_u_io, &mut mat_out)?;
        if !opts.quiet {
            eprintln!(
                "Using CPU ({} thread(s), SIMD={})",
                opts.threads,
                ffi::simd_name(st.simd_used)
            );
            eprintln!(
                "Reweighted {} sequences (L={}) with threshold {} to Beff={:.4} (mean={:.6}, min={:.6}, max={:.4})",
                nrow, ncol, opts.id_thresh, st.b_eff, st.w_mean, st.w_min, st.w_max
            );
            eprintln!(
                "Done in {} iters ({} evals), Final fx = {:.6}, xnorm = {:.6}",
                st.iters, st.evals, st.final_fx, st.x_norm
            );
        }
    }

    if let Some(ref raw_path) = opts.raw_file {
        io::write_raw_model(raw_path, ncol, &v_io, &e_u_io)?;
    }
    io::write_contact_matrix(&opts.output_path, ncol, &mat_out)?;
    Ok(())
}

fn main() {
    match parse_args() {
        Ok(None) => process::exit(0),
        Ok(Some(opts)) => {
            if let Err(e) = run(opts) {
                eprintln!("Error: {}", e);
                process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            process::exit(2);
        }
    }
}
