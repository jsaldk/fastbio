//! Clean-room pure-Rust + C11 AVX-512/AVX2 SIMD + dual CUDA 13/12 drop-in replacement
//! for RAxML 8.2.12 (Randomized Axelerated Maximum Likelihood).

pub mod aa_models;
pub mod alignment;
pub mod cli;
pub mod gpu;
pub mod gzip;
pub mod likelihood;
pub mod model;
pub mod optimize;
pub mod output;
pub mod pool;
pub mod search;
pub mod simd;
pub mod tree;

use crate::alignment::Alignment;
use crate::cli::{Algorithm, CliConfig, DeviceMode, VERSION_BANNER};
use crate::gpu::GpuBackend;
use crate::model::{ModelSpec, SubstModel};
use crate::output::{check_no_existing_outputs, write_outputs};
use crate::search::execute_algorithm;
use crate::simd::detect_simd;
use std::time::Instant;

pub fn run(cfg: CliConfig) -> Result<(), String> {
    if cfg.show_version {
        print!("{VERSION_BANNER}");
        return Ok(());
    }
    if cfg.show_help {
        cli::print_help();
        return Ok(());
    }
    if cfg.flag_check {
        println!("All command line flags are valid.");
        return Ok(());
    }

    let t0 = Instant::now();
    let run_id = cfg.run_id.as_deref().unwrap();
    check_no_existing_outputs(&cfg.work_dir, run_id)?;

    let simd = detect_simd(cfg.simd);

    // Pure CPU by default: NEVER dlopen CUDA unless --device gpu or --device auto is requested!
    let gpu_backend = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(GpuBackend::try_load(cfg.cuda_lib.as_deref())?),
        DeviceMode::Auto => GpuBackend::try_load(cfg.cuda_lib.as_deref()).ok(),
    };

    if cfg.algorithm == Algorithm::DrawBipartitions {
        let target_path = cfg.user_tree.as_ref().unwrap();
        let (_, taxa) = tree::Tree::from_newick_file_discover_taxa(target_path)?;
        let res = execute_algorithm(&cfg, None, None, simd, None, t0)?;
        write_outputs(&cfg, None, &taxa, &res, simd, t0.elapsed().as_secs_f64())?;
        return Ok(());
    }

    let model_str = cfg.model.as_deref().unwrap();
    let spec = ModelSpec::parse(model_str, cfg.disable_rate_het, cfg.dna_override.as_deref())?;
    let aln_path = cfg.alignment.as_ref().unwrap();
    let aln = Alignment::from_file(aln_path, spec.data_type)?;
    let model = SubstModel::new(spec, &aln.emp_freqs);

    let res = execute_algorithm(
        &cfg,
        Some(&aln),
        Some(model),
        simd,
        gpu_backend.as_ref(),
        t0,
    )?;
    write_outputs(
        &cfg,
        Some(&aln),
        &aln.taxa,
        &res,
        simd,
        t0.elapsed().as_secs_f64(),
    )?;
    Ok(())
}
