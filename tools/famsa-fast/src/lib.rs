pub mod cuda_loader;
pub mod lcs;
pub mod matrices;
pub mod params;
pub mod profile;
pub mod refine;
pub mod rng;
pub mod sequence;
pub mod tree;

use crate::cuda_loader::CudaBackend;
use crate::lcs::cpu_isa_name;
use crate::params::{DeviceMode, GuideTreeMethod, Params, RefineMode};
use crate::profile::{
    align_two_profiles, apply_path_to_gapped_seqs, run_progressive_alignment_with_info,
    DpScratch, Profile,
};
use crate::refine::refine_alignment;
use crate::sequence::{
    deduplicate_sorted, load_fasta_gapped, load_fasta_sequences, sort_sequences,
    write_fasta_from_col_maps, write_fasta_gapped, GappedSeq, Sequence,
};
use crate::tree::{
    build_guide_tree_checked, export_distance_matrix_csv, load_newick, save_newick,
    tree_from_unique, tree_to_unique, MstBackendInfo,
};
use std::time::Instant;

pub const VERSION: &str = "0.4.0 (FAMSA 2.5.2 parity)";

pub struct RunStats {
    pub n_sequences: usize,
    pub n_unique: usize,
    pub n_duplicates: usize,
    pub alignment_length: usize,
    pub mst_total_weight: Option<f64>,
    pub time_sort: f64,
    pub time_tree_build: f64,
    pub time_tree_store: f64,
    pub time_alignment: f64,
    pub time_refinement: f64,
    pub time_save: f64,
    pub time_total: f64,
    pub backend_label: String,
    pub stage1_backend: String,
    pub stage1_fallback_reason: Option<String>,
    pub stage2_backend: String,
    pub stage2_gpu_waves: usize,
    pub stage2_cpu_waves: usize,
    pub stage2_gpu_fallbacks: usize,
}

pub fn init_backend(mode: DeviceMode, gpu_id: i32) -> Result<Option<CudaBackend>, String> {
    match mode {
        DeviceMode::Cpu => Ok(None),
        DeviceMode::Auto => Ok(CudaBackend::try_load(gpu_id)),
        DeviceMode::Cuda => match CudaBackend::try_load(gpu_id) {
            Some(b) => Ok(Some(b)),
            None => Err(format!(
                "Error: --device cuda requested (gpu_id={}), but no usable CUDA runtime/device was found.",
                gpu_id
            )),
        },
    }
}

pub fn print_info(gpu_id: i32) {
    println!("famsa-fast {}", VERSION);
    println!("CPU SIMD ISA: {}", cpu_isa_name());
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("Logical CPUs: {}", cpus);
    match CudaBackend::try_load(gpu_id) {
        Some(gpu) => {
            println!(
                "CUDA Backend: AVAILABLE ({}, CC {}.{}, lib={})",
                gpu.device_name, gpu.cc_major, gpu.cc_minor, gpu.loaded_so
            );
        }
        None => {
            println!("CUDA Backend: UNAVAILABLE (CPU fallback active)");
        }
    }
}

pub fn run_pipeline(mut params: Params) -> Result<RunStats, String> {
    let t_total = Instant::now();

    // Configure Rayon thread pool
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(params.n_threads)
        .build_global();

    // 2-input Profile-Profile alignment mode (pure Stage 2+3 CPU)
    if params.profile_aligning {
        let backend_label = format!("CPU ({})", cpu_isa_name());
        let p1_seqs = load_fasta_gapped(&params.input_file_name)
            .map_err(|e| format!("Failed to read {}: {}", params.input_file_name, e))?;
        let f2 = params.input_file_name_2.as_ref().unwrap();
        let p2_seqs = load_fasta_gapped(f2)
            .map_err(|e| format!("Failed to read {}: {}", f2, e))?;

        let n_total = p1_seqs.len() + p2_seqs.len();
        params.adjust_for_n_seqs(n_total);

        let t_aln = Instant::now();
        let prof1 = Profile::from_gapped_seqs(&p1_seqs, &params);
        let prof2 = Profile::from_gapped_seqs(&p2_seqs, &params);
        let mut scratch = DpScratch::default();
        let (_merged, path, swapped) = align_two_profiles(&prof1, &prof2, &params, None, None, &mut scratch);
        let mut final_seqs = apply_path_to_gapped_seqs(&p1_seqs, &p2_seqs, &path, swapped);
        let time_alignment = t_aln.elapsed().as_secs_f64();

        let t_ref = Instant::now();
        refine_alignment(&mut final_seqs, &params);
        let time_refinement = t_ref.elapsed().as_secs_f64();

        let aln_len = final_seqs.first().map(|s| s.gapped_size).unwrap_or(0);
        let t_save = Instant::now();
        let refs: Vec<&GappedSeq> = final_seqs.iter().collect();
        let rare = if params.remove_rare_columns {
            Some(params.rare_column_threshold)
        } else {
            None
        };
        write_fasta_gapped(
            &params.output_file_name,
            &refs,
            params.gzipped_output,
            params.gzip_level,
            rare,
        )
        .map_err(|e| format!("Failed to write {}: {}", params.output_file_name, e))?;
        let time_save = t_save.elapsed().as_secs_f64();

        return Ok(RunStats {
            n_sequences: n_total,
            n_unique: n_total,
            n_duplicates: 0,
            alignment_length: aln_len,
            mst_total_weight: None,
            time_sort: 0.0,
            time_tree_build: 0.0,
            time_tree_store: 0.0,
            time_alignment,
            time_refinement,
            time_save,
            time_total: t_total.elapsed().as_secs_f64(),
            backend_label,
            stage1_backend: "none".to_string(),
            stage1_fallback_reason: None,
            stage2_backend: "cpu_profile_align".to_string(),
            stage2_gpu_waves: 0,
            stage2_cpu_waves: 0,
            stage2_gpu_fallbacks: 0,
        });
    }

    // Single-input MSA / distance / tree mode
    let mut sequences = load_fasta_sequences(&params.input_file_name)
        .map_err(|e| format!("Failed to read {}: {}", params.input_file_name, e))?;
    if sequences.is_empty() {
        return Err("Error: no sequences in input file".to_string());
    }

    let n_total = sequences.len();
    params.adjust_for_n_seqs(n_total);

    // Smart --device auto threshold: avoid ~0.7s CUDA context init latency on small inputs
    // where CPU SIMD finishes in milliseconds; --device cuda always uses CUDA.
    let use_cuda_auto = if params.export_distances {
        n_total >= 1000
    } else {
        n_total >= 3000
    };
    let effective_mode = match params.device_mode {
        DeviceMode::Auto => {
            if use_cuda_auto {
                DeviceMode::Auto
            } else {
                DeviceMode::Cpu
            }
        }
        other => other,
    };
    let cuda = init_backend(effective_mode, params.gpu_id)?;
    let backend_label = match &cuda {
        Some(g) => format!(
            "CUDA ({}, CC {}.{}) + CPU {}",
            g.device_name,
            g.cc_major,
            g.cc_minor,
            cpu_isa_name()
        ),
        None => format!("CPU ({})", cpu_isa_name()),
    };

    // Distance export mode (preserves input order, no sorting or deduplication)
    if params.export_distances {
        let t_tree = Instant::now();
        let seq_refs: Vec<&Sequence> = sequences.iter().collect();
        export_distance_matrix_csv(
            &params.output_file_name,
            &seq_refs,
            params.distance,
            params.calculate_pid,
            params.generate_square_matrix,
            cuda.as_ref(),
        )
        .map_err(|e| format!("Failed to export distances: {}", e))?;
        let time_tree_build = t_tree.elapsed().as_secs_f64();
        return Ok(RunStats {
            n_sequences: n_total,
            n_unique: n_total,
            n_duplicates: 0,
            alignment_length: 0,
            mst_total_weight: None,
            time_sort: 0.0,
            time_tree_build,
            time_tree_store: 0.0,
            time_alignment: 0.0,
            time_refinement: 0.0,
            time_save: 0.0,
            time_total: t_total.elapsed().as_secs_f64(),
            backend_label,
            stage1_backend: if cuda.is_some() { "cuda_dist".to_string() } else { "cpu_dist".to_string() },
            stage1_fallback_reason: None,
            stage2_backend: "none".to_string(),
            stage2_gpu_waves: 0,
            stage2_cpu_waves: 0,
            stage2_gpu_fallbacks: 0,
        });
    }

    // Stage 0: Sort & Deduplicate
    let t_sort = Instant::now();
    sort_sequences(&mut sequences);
    let (unique_indices, sorted_to_unique) = deduplicate_sorted(&sequences, params.keep_duplicates);
    let n_unique = unique_indices.len();
    let n_duplicates = n_total - n_unique;
    for (u_idx, &s_idx) in unique_indices.iter().enumerate() {
        sequences[s_idx].sequence_no = u_idx;
    }
    let time_sort = t_sort.elapsed().as_secs_f64();

    // Trivial case: 1 unique sequence
    if n_unique == 1 {
        let width = sequences[0].data.len();
        let cmap: Vec<u32> = (0..width as u32).collect();
        let t_save = Instant::now();
        let rare = if params.remove_rare_columns {
            Some(params.rare_column_threshold)
        } else {
            None
        };
        write_fasta_from_col_maps(
            &params.output_file_name,
            &sequences,
            &sorted_to_unique,
            &[cmap],
            width,
            params.gzipped_output,
            params.gzip_level,
            rare,
        )
        .map_err(|e| format!("Failed to save alignment: {}", e))?;
        return Ok(RunStats {
            n_sequences: n_total,
            n_unique: 1,
            n_duplicates,
            alignment_length: width,
            mst_total_weight: Some(0.0),
            time_sort,
            time_tree_build: 0.0,
            time_tree_store: 0.0,
            time_alignment: 0.0,
            time_refinement: 0.0,
            time_save: t_save.elapsed().as_secs_f64(),
            time_total: t_total.elapsed().as_secs_f64(),
            backend_label,
            stage1_backend: "trivial".to_string(),
            stage1_fallback_reason: None,
            stage2_backend: "none".to_string(),
            stage2_gpu_waves: 0,
            stage2_cpu_waves: 0,
            stage2_gpu_fallbacks: 0,
        });
    }

    // Stage 1: Guide Tree
    let t_tree = Instant::now();
    let unique_refs: Vec<&Sequence> = unique_indices.iter().map(|&idx| &sequences[idx]).collect();
    let (mut tree, mst_weight, stage1_info) = if params.gt_method == GuideTreeMethod::Imported {
        let tree_file = params.guide_tree_in_file.as_ref().unwrap();
        let mut t = load_newick(tree_file, &sequences)?;
        tree_to_unique(&mut t, &sorted_to_unique, n_unique);
        (
            t,
            None,
            MstBackendInfo {
                backend: "imported".to_string(),
                fallback_reason: None,
            },
        )
    } else {
        build_guide_tree_checked(
            &unique_refs,
            params.gt_method,
            params.gt_heuristic,
            params.distance,
            &params.medoid,
            cuda.as_ref(),
        )?
    };
    let time_tree_build = t_tree.elapsed().as_secs_f64();

    if params.export_tree {
        let t_store = Instant::now();
        tree_from_unique(&mut tree, &sorted_to_unique);
        save_newick(&params.output_file_name, &sequences, &tree)
            .map_err(|e| format!("Failed to save Newick tree: {}", e))?;
        return Ok(RunStats {
            n_sequences: n_total,
            n_unique,
            n_duplicates,
            alignment_length: 0,
            mst_total_weight: mst_weight,
            time_sort,
            time_tree_build,
            time_tree_store: t_store.elapsed().as_secs_f64(),
            time_alignment: 0.0,
            time_refinement: 0.0,
            time_save: 0.0,
            time_total: t_total.elapsed().as_secs_f64(),
            backend_label,
            stage1_backend: stage1_info.backend,
            stage1_fallback_reason: stage1_info.fallback_reason,
            stage2_backend: "none".to_string(),
            stage2_gpu_waves: 0,
            stage2_cpu_waves: 0,
            stage2_gpu_fallbacks: 0,
        });
    }

    // Stage 2: Progressive Alignment (Dynamic CPU SIMD Wavefront default; opt-in GPU Wave DP via FAMSA_GPU_WAVE_DP=1)
    let t_aln = Instant::now();
    let (mut aln_width, leaf_col_maps, root_prof, stage2_info) =
        run_progressive_alignment_with_info(&unique_refs, &tree, &params, cuda.as_ref());
    drop(root_prof);
    let time_alignment = t_aln.elapsed().as_secs_f64();

    let backend_label = match &cuda {
        Some(g) => format!(
            "Hybrid CUDA ({}, CC {}.{}) [Stage1: {} | Stage2: {} ({})]",
            g.device_name,
            g.cc_major,
            g.cc_minor,
            stage1_info.backend,
            stage2_info.backend,
            cpu_isa_name()
        ),
        None => format!(
            "CPU ({}) [Stage1: {} | Stage2: {}]",
            cpu_isa_name(),
            stage1_info.backend,
            stage2_info.backend
        ),
    };

    // Stage 3: Iterative Refinement (only materialize GappedSeqs when refinement actually runs!)
    let do_refine = match params.refinement_mode {
        RefineMode::Off => false,
        RefineMode::On => n_unique >= 2,
        RefineMode::Auto => n_unique >= 2 && n_unique <= params.thr_refinement,
    };

    let rare = if params.remove_rare_columns {
        Some(params.rare_column_threshold)
    } else {
        None
    };

    let (time_refinement, time_save) = if do_refine {
        let t_ref = Instant::now();
        let mut unique_gapped: Vec<GappedSeq> = unique_refs
            .iter()
            .enumerate()
            .map(|(u_idx, s)| GappedSeq::from_col_map(s, &leaf_col_maps[u_idx], aln_width))
            .collect();
        refine_alignment(&mut unique_gapped, &params);
        let time_ref = t_ref.elapsed().as_secs_f64();

        aln_width = unique_gapped.first().map(|s| s.gapped_size).unwrap_or(0);

        // Restore duplicates & original input ordering
        let t_save = Instant::now();
        let mut by_u_idx: Vec<usize> = vec![0; n_unique];
        for (pos, gs) in unique_gapped.iter().enumerate() {
            by_u_idx[gs.sequence_no] = pos;
        }
        let mut final_ordered: Vec<GappedSeq> = Vec::with_capacity(n_total);
        let mut orig_to_sorted = vec![0usize; n_total];
        for (si, s) in sequences.iter().enumerate() {
            orig_to_sorted[s.original_no] = si;
        }
        for (orig_i, &si) in orig_to_sorted.iter().enumerate().take(n_total) {
            let rep = &unique_gapped[by_u_idx[sorted_to_unique[si]]];
            let mut gs = rep.clone();
            gs.id = sequences[si].id.clone();
            gs.original_no = orig_i;
            gs.uppercase = sequences[si].uppercase.clone();
            gs.extra_symbols = sequences[si].extra_symbols.clone();
            final_ordered.push(gs);
        }
        let refs: Vec<&GappedSeq> = final_ordered.iter().collect();
        write_fasta_gapped(
            &params.output_file_name,
            &refs,
            params.gzipped_output,
            params.gzip_level,
            rare,
        )
        .map_err(|e| format!("Failed to save alignment: {}", e))?;
        (time_ref, t_save.elapsed().as_secs_f64())
    } else {
        // Zero-copy parallel materialization directly from leaf_col_maps into output FASTA!
        let t_save = Instant::now();
        write_fasta_from_col_maps(
            &params.output_file_name,
            &sequences,
            &sorted_to_unique,
            &leaf_col_maps,
            aln_width,
            params.gzipped_output,
            params.gzip_level,
            rare,
        )
        .map_err(|e| format!("Failed to save alignment: {}", e))?;
        (0.0, t_save.elapsed().as_secs_f64())
    };

    Ok(RunStats {
        n_sequences: n_total,
        n_unique,
        n_duplicates,
        alignment_length: aln_width,
        mst_total_weight: mst_weight,
        time_sort,
        time_tree_build,
        time_tree_store: 0.0,
        time_alignment,
        time_refinement,
        time_save,
        time_total: t_total.elapsed().as_secs_f64(),
        backend_label,
        stage1_backend: stage1_info.backend,
        stage1_fallback_reason: stage1_info.fallback_reason,
        stage2_backend: stage2_info.backend,
        stage2_gpu_waves: stage2_info.gpu_waves,
        stage2_cpu_waves: stage2_info.cpu_waves,
        stage2_gpu_fallbacks: stage2_info.gpu_fallbacks,
    })
}

/// C ABI entry point exported by libfamsa_fast.so
#[no_mangle]
pub extern "C" fn famsa_fast_cpu_isa() -> i32 {
    unsafe { crate::lcs::famsa_cpu_detect_isa() }
}
