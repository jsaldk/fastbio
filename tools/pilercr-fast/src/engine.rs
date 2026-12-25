//! End-to-end deterministic PILER-CR engine:
//! Stage 0: Fast plain/gzip multi-FASTA load
//! Stage 1: Exact 256-bp block tandem-repeat seed scan (CPU AVX-512/AVX2/scalar or opt-in CUDA 13/12)
//! Stage 2: Parallel region-level local alignment, pile clustering, refinement & filtering
//! Stage 3: Deterministic report & consensus FASTA output.

use crate::align::AlignScratch;
use crate::cli::{Config, DeviceMode};
use crate::crispr::{
    detect_arrays_in_region_with_scratch, resolve_overlaps, scan_params, CrisprArray,
};
use crate::cuda::CudaBackend;
use crate::fasta::{load_fasta, PackedFasta};
use crate::report::format_report;
use crate::simd::{scan_blocks_slice, simd_name};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
struct CandidateRegion {
    contig_idx: usize,
    start: usize,
    end: usize,
}

pub fn run(cfg: &Config) -> Result<(), String> {
    let t0 = Instant::now();
    let (d_min, d_max, seed_k, verify_len, verify_min_matches) = scan_params(cfg);

    let fasta = load_fasta(&cfg.in_path, d_max as usize)?;
    let t_read = t0.elapsed();

    if !cfg.quiet {
        eprintln!(
            "pilercr-fast v{}: loaded {} sequences ({} bp) in {:.3}s",
            env!("CARGO_PKG_VERSION"),
            fasta.contigs.len(),
            fasta.total_bases,
            t_read.as_secs_f64()
        );
    }

    let arrays = detect_all(&fasta, cfg, d_min, d_max, seed_k, verify_len, verify_min_matches)?;
    let (report_txt, seq_txt) = format_report(&arrays, &fasta.contigs, cfg);

    write_buffered(&cfg.out_path, report_txt.as_bytes())
        .map_err(|e| format!("cannot write report '{}': {e}", cfg.out_path.display()))?;

    if let Some(ref seq_path) = cfg.seq_path {
        write_buffered(seq_path, seq_txt.as_bytes())
            .map_err(|e| format!("cannot write seq FASTA '{}': {e}", seq_path.display()))?;
    }

    if !cfg.quiet {
        eprintln!(
            "pilercr-fast: {} putative CRISPR arrays found in {:.3}s",
            arrays.len(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn detect_all(
    fasta: &PackedFasta,
    cfg: &Config,
    d_min: u32,
    d_max: u32,
    seed_k: u32,
    verify_len: u32,
    verify_min_matches: u32,
) -> Result<Vec<CrisprArray>, String> {
    if fasta.logical_len == 0 || fasta.contigs.is_empty() {
        return Ok(Vec::new());
    }

    let n_blocks = fasta.logical_len.div_ceil(256);
    let mut block_flags = vec![0u8; n_blocks];

    let t_scan0 = Instant::now();
    // Stage 1: Exact 256-bp block tandem-repeat seed scan
    // IMPORTANT: Never call CudaBackend::try_load in default DeviceMode::Cpu!
    let used_gpu = match cfg.device {
        DeviceMode::Cpu => false,
        DeviceMode::Gpu => {
            let mut backend = CudaBackend::try_load(cfg.gpu_device)
                .map_err(|e| format!("GPU requested (--device gpu) but unavailable: {e}"))?;
            if !cfg.quiet {
                eprintln!(
                    "pilercr-fast: using GPU {} (cc {}.{}, lib {})",
                    backend.device_name, backend.cc_major, backend.cc_minor, backend.lib_path
                );
            }
            backend.scan_blocks(
                &fasta.seq,
                fasta.logical_len,
                n_blocks,
                d_min,
                d_max,
                seed_k,
                verify_len,
                verify_min_matches,
                &mut block_flags,
            )?;
            true
        }
        DeviceMode::Auto => match CudaBackend::try_load(cfg.gpu_device) {
            Ok(mut backend) => {
                if !cfg.quiet {
                    eprintln!(
                        "pilercr-fast: auto-selected GPU {} (cc {}.{}, lib {})",
                        backend.device_name, backend.cc_major, backend.cc_minor, backend.lib_path
                    );
                }
                match backend.scan_blocks(
                    &fasta.seq,
                    fasta.logical_len,
                    n_blocks,
                    d_min,
                    d_max,
                    seed_k,
                    verify_len,
                    verify_min_matches,
                    &mut block_flags,
                ) {
                    Ok(()) => true,
                    Err(e) => {
                        if !cfg.quiet {
                            eprintln!("pilercr-fast: GPU scan failed ({e}), falling back to CPU");
                        }
                        false
                    }
                }
            }
            Err(_) => false,
        },
    };

    if !used_gpu {
        if !cfg.quiet {
            eprintln!(
                "pilercr-fast: CPU mode ({}, {} threads)",
                simd_name(),
                cfg.threads
            );
        }
        scan_blocks_cpu_parallel(
            &fasta.seq,
            fasta.logical_len,
            d_min,
            d_max,
            seed_k,
            verify_len,
            verify_min_matches,
            cfg.threads,
            &mut block_flags,
        );
    }

    let t_scan = t_scan0.elapsed();
    let active_blocks = block_flags.iter().filter(|&&f| f != 0).count();

    // Merge active blocks into padded per-contig candidate regions
    let regions = build_candidate_regions(fasta, &block_flags, d_max as usize, cfg.max_repeat);
    if !cfg.quiet {
        let cand_bp: usize = regions.iter().map(|r| r.end - r.start).sum();
        eprintln!(
            "pilercr-fast: scan {:.3}s ({active_blocks}/{n_blocks} blocks active, {} regions, {} bp)",
            t_scan.as_secs_f64(),
            regions.len(),
            cand_bp
        );
    }
    if regions.is_empty() {
        return Ok(Vec::new());
    }

    // Stage 2: Parallel deterministic CRISPR array detection over candidate regions
    let n_regions = regions.len();
    let workers = cfg.threads.min(n_regions).max(1);
    let mut per_region: Vec<Vec<CrisprArray>> = (0..n_regions).map(|_| Vec::new()).collect();

    if workers == 1 {
        let mut scratch = AlignScratch::new();
        for (ri, reg) in regions.iter().enumerate() {
            let c = &fasta.contigs[reg.contig_idx];
            let contig_slice = &fasta.seq[c.offset..c.offset + c.len];
            per_region[ri] = detect_arrays_in_region_with_scratch(
                contig_slice,
                reg.contig_idx,
                reg.start,
                reg.end,
                cfg,
                &mut scratch,
            );
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let seq_ref = &fasta.seq;
        let contigs_ref = &fasta.contigs;
        let regions_ref = &regions;

        let chunks: Vec<Vec<(usize, Vec<CrisprArray>)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let next_ref = &next_idx;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    let mut scratch = AlignScratch::new();
                    loop {
                        let ri = next_ref.fetch_add(1, Ordering::Relaxed);
                        if ri >= n_regions {
                            break;
                        }
                        let reg = regions_ref[ri];
                        let c = &contigs_ref[reg.contig_idx];
                        let contig_slice = &seq_ref[c.offset..c.offset + c.len];
                        let found = detect_arrays_in_region_with_scratch(
                            contig_slice,
                            reg.contig_idx,
                            reg.start,
                            reg.end,
                            cfg,
                            &mut scratch,
                        );
                        if !found.is_empty() {
                            local.push((ri, found));
                        }
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for local in chunks {
            for (ri, found) in local {
                per_region[ri] = found;
            }
        }
    }

    let mut all_arrays: Vec<CrisprArray> = Vec::new();
    for v in per_region {
        all_arrays.extend(v);
    }

    // Final deterministic overlap resolution & sorting by (contig_idx, start, end)
    Ok(resolve_overlaps(all_arrays))
}

#[allow(clippy::too_many_arguments)]
fn scan_blocks_cpu_parallel(
    seq: &[u8],
    seq_len: usize,
    d_min: u32,
    d_max: u32,
    seed_k: u32,
    verify_len: u32,
    verify_min_matches: u32,
    threads: usize,
    out_flags: &mut [u8],
) {
    let n_blocks = out_flags.len();
    let workers = threads.min(n_blocks.div_ceil(16)).max(1);
    if workers == 1 {
        scan_blocks_slice(
            seq,
            seq_len,
            0,
            d_min,
            d_max,
            seed_k,
            verify_len,
            verify_min_matches,
            out_flags,
        );
        return;
    }

    // Contiguous disjoint slices — zero lock contention, zero spin-barrier livelock under taskset -c 0
    let chunk_size = n_blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        for (wi, slice) in out_flags.chunks_mut(chunk_size).enumerate() {
            let blk_start = wi * chunk_size;
            scope.spawn(move || {
                scan_blocks_slice(
                    seq,
                    seq_len,
                    blk_start,
                    d_min,
                    d_max,
                    seed_k,
                    verify_len,
                    verify_min_matches,
                    slice,
                );
            });
        }
    });
}

fn build_candidate_regions(
    fasta: &PackedFasta,
    block_flags: &[u8],
    d_max: usize,
    max_repeat: usize,
) -> Vec<CandidateRegion> {
    let pad = (d_max + max_repeat).max(192);
    let merge_gap = d_max + max_repeat;
    let mut regions: Vec<CandidateRegion> = Vec::new();

    for (ci, c) in fasta.contigs.iter().enumerate() {
        if c.len < 32 {
            continue;
        }
        let b_first = c.offset / 256;
        let b_last = (c.offset + c.len - 1) / 256;

        let mut cur_start: Option<usize> = None;
        let mut cur_end: usize = 0;

        for (b, &flag) in block_flags
            .iter()
            .enumerate()
            .take(b_last + 1)
            .skip(b_first)
        {
            if flag == 0 {
                continue;
            }
            let global_lo = b * 256;
            let global_hi = (b + 1) * 256;
            let local_lo = global_lo.saturating_sub(c.offset);
            let local_hi = global_hi.saturating_sub(c.offset).min(c.len);
            let r_lo = local_lo.saturating_sub(pad);
            let r_hi = (local_hi + pad).min(c.len);

            if let Some(cs) = cur_start {
                if r_lo <= cur_end + merge_gap {
                    if r_hi > cur_end {
                        cur_end = r_hi;
                    }
                } else {
                    regions.push(CandidateRegion {
                        contig_idx: ci,
                        start: cs,
                        end: cur_end,
                    });
                    cur_start = Some(r_lo);
                    cur_end = r_hi;
                }
            } else {
                cur_start = Some(r_lo);
                cur_end = r_hi;
            }
        }
        if let Some(cs) = cur_start {
            regions.push(CandidateRegion {
                contig_idx: ci,
                start: cs,
                end: cur_end,
            });
        }
    }
    regions
}

fn write_buffered(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    writer.write_all(data)?;
    writer.flush()
}
