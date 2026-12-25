pub mod cli;
pub mod cluster;
pub mod gpu;
pub mod graph;
pub mod gzip;
pub mod io;
pub mod simd;
pub mod tnf;

use crate::cli::Config;
use crate::cluster::{filter_and_number_bins, recruit_lost_and_small, run_progressive_lpa};
use crate::gpu::try_init_gpu;
use crate::graph::build_knn_csr;
use crate::io::{read_depth_file, read_fasta, write_outputs, OutputSummary};
use crate::simd::resolve_simd;
use crate::tnf::{clamped_inv_len, extract_tnf_parallel};
use std::time::Instant;

pub fn resolve_threads(req: usize) -> usize {
    if req > 0 {
        req
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

pub fn run_pipeline(cfg: &Config) -> Result<OutputSummary, String> {
    let t0 = Instant::now();
    let num_threads = resolve_threads(cfg.num_threads);
    let active_simd = resolve_simd(cfg.simd)?;
    let gpu_backend = try_init_gpu(cfg.device, cfg.gpu_id)?;

    if cfg.verbose || cfg.debug {
        let backend_desc = match &gpu_backend {
            Some(g) => format!(
                "gpu ({} sm_{}{}, {})",
                g.device_name, g.cc_major, g.cc_minor, g.flavor
            ),
            None => format!("cpu ({}, {} threads)", active_simd.label(), num_threads),
        };
        eprintln!(
            "metabat2-fast v0.2.0 using minContig {}, minCV {:.1}, minCVSum {:.1}, maxP {:.0}%, minS {:.0}, maxEdges {}, backend {}",
            cfg.min_contig, cfg.min_cv, cfg.min_cv_sum, cfg.max_p, cfg.min_s, cfg.max_edges, backend_desc
        );
    }

    // 1. Read FASTA (plain or .gz) and optional depth file
    let contigs = read_fasta(&cfg.in_file)?;
    let depth = match &cfg.abd_file {
        Some(p) => Some(read_depth_file(p, cfg.cv_ext)?),
        None => None,
    };
    let n_samples = depth.as_ref().map(|d| d.n_samples).unwrap_or(0);

    // 2. Partition contigs into large (>= minContig), small (1000..minContig), tooShort (<1000), lowDepth
    let mut large_orig_idx: Vec<usize> = Vec::new();
    let mut small_orig_idx: Vec<usize> = Vec::new();
    let mut is_too_short = vec![false; contigs.len()];
    let mut is_low_depth = vec![false; contigs.len()];

    let mut large_abd_mean: Vec<f32> = Vec::new();
    let mut large_abd_var: Vec<f32> = Vec::new();
    let mut small_abd_mean: Vec<f32> = Vec::new();
    let mut small_abd_var: Vec<f32> = Vec::new();

    for (idx, c) in contigs.iter().enumerate() {
        let clen = c.seq.len();
        if clen < 1000 {
            is_too_short[idx] = true;
            continue;
        }
        if let Some(ref dt) = depth {
            if let Some((means, vars)) = dt.by_name.get(&c.name) {
                let eff_sum: f32 = means
                    .iter()
                    .copied()
                    .filter(|&m| m >= cfg.min_cv)
                    .sum();
                if eff_sum < cfg.min_cv_sum {
                    is_low_depth[idx] = true;
                    continue;
                }
                if clen >= cfg.min_contig {
                    large_orig_idx.push(idx);
                    large_abd_mean.extend_from_slice(means);
                    large_abd_var.extend_from_slice(vars);
                } else {
                    small_orig_idx.push(idx);
                    small_abd_mean.extend_from_slice(means);
                    small_abd_var.extend_from_slice(vars);
                }
            } else {
                is_low_depth[idx] = true;
            }
        } else if clen >= cfg.min_contig {
            large_orig_idx.push(idx);
        } else {
            small_orig_idx.push(idx);
        }
    }

    if cfg.verbose || cfg.debug {
        eprintln!(
            "[{:.2}s] Contigs: {} total, {} large (>={}), {} small (1000..{}), {} samples",
            t0.elapsed().as_secs_f64(),
            contigs.len(),
            large_orig_idx.len(),
            cfg.min_contig,
            small_orig_idx.len(),
            cfg.min_contig,
            n_samples
        );
    }

    let mut contig_bin = vec![0usize; contigs.len()];
    let mut num_bins = 0usize;

    if !large_orig_idx.is_empty() {
        // 3. Extract 136-canonical TNF vectors for large contigs
        let large_seqs: Vec<&[u8]> = large_orig_idx
            .iter()
            .map(|&idx| contigs[idx].seq.as_slice())
            .collect();
        let large_lens: Vec<usize> = large_seqs.iter().map(|s| s.len()).collect();
        let inv_len: Vec<f32> = large_lens.iter().map(|&l| clamped_inv_len(l)).collect();

        let (large_tnf_q14, large_tnf_f32) = extract_tnf_parallel(&large_seqs, num_threads);

        if cfg.verbose || cfg.debug {
            eprintln!(
                "[{:.2}s] Finished TNF calculation for {} large contigs",
                t0.elapsed().as_secs_f64(),
                large_orig_idx.len()
            );
        }

        // 4. Build tiled all-vs-all k-NN graph (CPU SIMD default or opt-in CUDA GPU)
        let csr = build_knn_csr(
            &large_tnf_q14,
            &inv_len,
            &large_abd_mean,
            &large_abd_var,
            large_orig_idx.len(),
            n_samples,
            cfg.max_edges,
            cfg.min_s,
            cfg.max_p,
            cfg.p_tnf,
            cfg.min_cv,
            num_threads,
            active_simd,
            gpu_backend.as_ref(),
        )?;

        if cfg.verbose || cfg.debug {
            eprintln!(
                "[{:.2}s] Built k-NN graph ({} vertices, {} undirected edges, pTNF={:.2}%)",
                t0.elapsed().as_secs_f64(),
                csr.n_nodes,
                csr.n_undirected_edges,
                csr.p_tnf_pct
            );
        }

        // 5. Progressive deterministic label propagation + minClsSize filtering
        let raw_labels = run_progressive_lpa(&csr, &large_lens, cfg.min_s, cfg.seed);
        let (mut large_bin, k_bins) =
            filter_and_number_bins(&raw_labels, &large_lens, cfg.min_cls_size);
        num_bins = k_bins;

        // 6. Optional lost-contig & small-contig recruitment
        let small_bin = if !cfg.no_add && num_bins > 0 {
            let small_seqs: Vec<&[u8]> = small_orig_idx
                .iter()
                .map(|&idx| contigs[idx].seq.as_slice())
                .collect();
            let small_lens: Vec<usize> = small_seqs.iter().map(|s| s.len()).collect();
            let (small_tnf_q14, _) = if small_seqs.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                extract_tnf_parallel(&small_seqs, num_threads)
            };
            recruit_lost_and_small(
                num_bins,
                &mut large_bin,
                &large_lens,
                &large_tnf_q14,
                &large_tnf_f32,
                &large_abd_mean,
                &large_abd_var,
                &small_lens,
                &small_tnf_q14,
                &small_abd_mean,
                &small_abd_var,
                n_samples,
                cfg.min_s,
                cfg.min_cv,
            )
        } else {
            vec![0usize; small_orig_idx.len()]
        };

        for (local, &orig) in large_orig_idx.iter().enumerate() {
            contig_bin[orig] = large_bin[local];
        }
        for (local, &orig) in small_orig_idx.iter().enumerate() {
            contig_bin[orig] = small_bin[local];
        }
    }

    // 7. Write outputs
    let summary = write_outputs(
        cfg,
        &contigs,
        &contig_bin,
        &is_too_short,
        &is_low_depth,
        num_bins,
    )?;

    println!(
        "{} bins ({} bases in total) formed.",
        summary.num_bins, summary.total_binned_bases
    );

    if cfg.verbose || cfg.debug {
        eprintln!(
            "[{:.2}s] Done ({} large bp + {} small bp binned)",
            t0.elapsed().as_secs_f64(),
            summary.binned_large_bases,
            summary.binned_small_bases
        );
    }

    Ok(summary)
}
