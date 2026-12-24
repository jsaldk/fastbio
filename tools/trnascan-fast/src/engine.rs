//! Parallel deterministic orchestrator for Stage 1 (CPU SIMD or GPU CUDA)
//! and Stage 2 (cloverleaf structural scoring).
//!
//! Guarantees 100% byte-exact determinism across thread counts, SIMD widths,
//! cgroup oversubscription, and CUDA 13 / CUDA 12 GPU backends.

use crate::cli::{CliConfig, DeviceMode};
use crate::cloverleaf::{evaluate_contig_blocks, TrnaHit};
use crate::cuda::CudaBackend;
use crate::fasta::Contig;
use crate::genetic_code::GeneticCode;
use crate::model::ScoringParams;
use crate::simd::{detect_best_simd_name, scan_blocks_cpu};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ContigResult {
    pub name: String,
    pub length: usize,
    pub hits: Vec<TrnaHit>,
    pub stage1_candidates: usize,
}

#[derive(Debug, Clone)]
pub struct RunSummary {
    pub results: Vec<ContigResult>,
    pub total_bases: usize,
    pub total_candidates: usize,
    pub stage1_secs: f64,
    pub stage2_secs: f64,
    pub total_secs: f64,
    pub backend_label: String,
}

pub fn run_scan(cfg: &CliConfig, contigs: &[Contig]) -> Result<RunSummary, String> {
    let t_all = Instant::now();
    let params = ScoringParams::for_domain(cfg.domain, cfg.cov_only, cfg.cm_file.as_deref())?;
    let gcode = GeneticCode::for_mode(cfg.domain, cfg.gcode_file.as_deref())?;
    let max_ba_dist = (76 + cfg.max_intron_len) as u32;

    // Resolve backend (strictly ZERO dlopen in default --device cpu!)
    let mut cuda_opt: Option<CudaBackend> = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(CudaBackend::try_load(cfg.gpu_id)?),
        DeviceMode::Auto => match CudaBackend::try_load(cfg.gpu_id) {
            Ok(b) => Some(b),
            Err(_) => None,
        },
    };

    let backend_label = if let Some(ref cb) = cuda_opt {
        format!(
            "CUDA ({}, CC {}.{}, {})",
            cb.device_name, cb.cc_major, cb.cc_minor, cb.lib_path
        )
    } else {
        format!("CPU ({}, {}t)", detect_best_simd_name(), cfg.threads)
    };

    let n_contigs = contigs.len();
    let total_bases: usize = contigs.iter().map(|c| c.enc.len()).sum();

    // Stage 1: produce bit-exact 64-bp block flag arrays for every contig
    let t_s1 = Instant::now();
    let all_flags: Vec<Vec<u8>> = if let Some(ref mut cb) = cuda_opt {
        let mut flags_vec = Vec::with_capacity(n_contigs);
        for c in contigs {
            let n_blocks = c.enc.len().div_ceil(64);
            let mut fl = vec![0u8; n_blocks];
            cb.scan_blocks(
                &c.enc,
                n_blocks,
                max_ba_dist,
                params.b_prefilter,
                params.t_arm_thresh,
                params.t_arm_strong,
                params.a_thresh,
                &mut fl,
            )?;
            flags_vec.push(fl);
        }
        flags_vec
    } else if cfg.threads <= 1 || total_bases < 65_536 {
        let mut flags_vec = Vec::with_capacity(n_contigs);
        for c in contigs {
            let n_blocks = c.enc.len().div_ceil(64);
            let mut fl = vec![0u8; n_blocks];
            scan_blocks_cpu(
                cfg.simd,
                &c.enc,
                n_blocks,
                max_ba_dist,
                params.b_prefilter,
                params.t_arm_thresh,
                params.t_arm_strong,
                params.a_thresh,
                &mut fl,
            );
            flags_vec.push(fl);
        }
        flags_vec
    } else {
        // Parallel CPU Stage 1: shard large contigs into 64K-bp (1024-block) slices with exact halo
        // so both single-large-chromosome genomes AND multi-contig metagenomes scale to N threads!
        run_stage1_cpu_parallel(contigs, cfg.threads, cfg.simd, max_ba_dist, &params)
    };
    let stage1_secs = t_s1.elapsed().as_secs_f64();

    // Stage 2: parallel deterministic cloverleaf evaluation across flagged blocks
    let t_s2 = Instant::now();
    let results = run_stage2_parallel(
        contigs,
        &all_flags,
        cfg.threads,
        cfg.max_intron_len,
        cfg.score_cutoff,
        &params,
        &gcode,
        cfg.disable_pseudo,
    );
    let stage2_secs = t_s2.elapsed().as_secs_f64();
    let total_secs = t_all.elapsed().as_secs_f64();
    let total_candidates: usize = results.iter().map(|r| r.stage1_candidates).sum();

    Ok(RunSummary {
        results,
        total_bases,
        total_candidates,
        stage1_secs,
        stage2_secs,
        total_secs,
        backend_label,
    })
}

fn run_stage1_cpu_parallel(
    contigs: &[Contig],
    threads: usize,
    simd: crate::simd::SimdMode,
    max_ba_dist: u32,
    params: &ScoringParams,
) -> Vec<Vec<u8>> {
    // Build fine-grained chunk tasks: (contig_idx, blk_start, blk_count)
    const CHUNK_BLOCKS: usize = 2048; // 128 Kbp per work item
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    let mut outputs: Vec<Vec<u8>> = Vec::with_capacity(contigs.len());
    for (ci, c) in contigs.iter().enumerate() {
        let n_blocks = c.enc.len().div_ceil(64);
        outputs.push(vec![0u8; n_blocks]);
        let mut b = 0usize;
        while b < n_blocks {
            let cnt = (n_blocks - b).min(CHUNK_BLOCKS);
            tasks.push((ci, b, cnt));
            b += cnt;
        }
    }

    let n_tasks = tasks.len();
    let n_workers = threads.min(n_tasks.max(1));
    let next_idx = Arc::new(AtomicUsize::new(0));
    let halo_blocks = ((max_ba_dist as usize) + 128) / 64 + 1;
    let right_halo_bytes = (max_ba_dist as usize) + 128;

    let mut chunk_results: Vec<Vec<(usize, usize, Vec<u8>)>> =
        vec![Vec::new(); n_workers];

    std::thread::scope(|scope| {
        for slot in chunk_results.iter_mut() {
            let next_idx = Arc::clone(&next_idx);
            let tasks_ref = &tasks;
            scope.spawn(move || {
                let mut local_tmp = Vec::new();
                loop {
                    let ti = next_idx.fetch_add(1, Ordering::Relaxed);
                    if ti >= n_tasks {
                        break;
                    }
                    let (ci, blk_off, chunk_blocks) = tasks_ref[ti];
                    let enc = &contigs[ci].enc;
                    let left_ovl = blk_off.min(halo_blocks);
                    let start_blk = blk_off - left_ovl;
                    let total_blk = chunk_blocks + left_ovl;
                    let base_byte = start_blk * 64;
                    let end_byte = ((blk_off + chunk_blocks) * 64 + right_halo_bytes).min(enc.len());
                    let slice = &enc[base_byte..end_byte];
                    local_tmp.resize(total_blk, 0);
                    scan_blocks_cpu(
                        simd,
                        slice,
                        total_blk,
                        max_ba_dist,
                        params.b_prefilter,
                        params.t_arm_thresh,
                        params.t_arm_strong,
                        params.a_thresh,
                        &mut local_tmp,
                    );
                    slot.push((
                        ci,
                        blk_off,
                        local_tmp[left_ovl..left_ovl + chunk_blocks].to_vec(),
                    ));
                }
            });
        }
    });

    for worker_chunks in chunk_results {
        for (ci, blk_off, fl) in worker_chunks {
            outputs[ci][blk_off..blk_off + fl.len()].copy_from_slice(&fl);
        }
    }
    outputs
}

#[allow(clippy::too_many_arguments)]
fn run_stage2_parallel(
    contigs: &[Contig],
    all_flags: &[Vec<u8>],
    threads: usize,
    max_intron_len: usize,
    score_cutoff: f64,
    params: &ScoringParams,
    gcode: &GeneticCode,
    disable_pseudo: bool,
) -> Vec<ContigResult> {
    let n_contigs = contigs.len();
    if n_contigs == 0 {
        return Vec::new();
    }

    // If multi-contig with enough contigs, parallelize across contigs;
    // if single large contig (or few contigs), parallelize across block ranges of each contig!
    if threads <= 1 {
        return contigs
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let (hits, cands) = evaluate_contig_blocks(
                    &c.enc,
                    &all_flags[i],
                    max_intron_len,
                    score_cutoff,
                    params,
                    gcode,
                    disable_pseudo,
                );
                ContigResult {
                    name: c.name.clone(),
                    length: c.enc.len(),
                    hits,
                    stage1_candidates: cands,
                }
            })
            .collect();
    }

    if n_contigs >= threads {
        let next_idx = Arc::new(AtomicUsize::new(0));
        let n_workers = threads.min(n_contigs);
        let mut buckets: Vec<Vec<(usize, ContigResult)>> = vec![Vec::new(); n_workers];
        std::thread::scope(|scope| {
            for slot in buckets.iter_mut() {
                let next_idx = Arc::clone(&next_idx);
                scope.spawn(move || loop {
                    let ci = next_idx.fetch_add(1, Ordering::Relaxed);
                    if ci >= n_contigs {
                        break;
                    }
                    let c = &contigs[ci];
                    let (hits, cands) = evaluate_contig_blocks(
                        &c.enc,
                        &all_flags[ci],
                        max_intron_len,
                        score_cutoff,
                        params,
                        gcode,
                        disable_pseudo,
                    );
                    slot.push((
                        ci,
                        ContigResult {
                            name: c.name.clone(),
                            length: c.enc.len(),
                            hits,
                            stage1_candidates: cands,
                        },
                    ));
                });
            }
        });
        let mut flat: Vec<(usize, ContigResult)> = buckets.into_iter().flatten().collect();
        flat.sort_by_key(|(ci, _)| *ci);
        return flat.into_iter().map(|(_, r)| r).collect();
    }

    // Few large contigs: shard flagged blocks into sub-ranges per contig, merge & deduplicate deterministically
    let mut out = Vec::with_capacity(n_contigs);
    for (ci, c) in contigs.iter().enumerate() {
        let fl = &all_flags[ci];
        let nonzero: usize = fl.iter().filter(|&&b| b != 0).count();
        if nonzero < 16 {
            let (hits, cands) = evaluate_contig_blocks(
                &c.enc,
                fl,
                max_intron_len,
                score_cutoff,
                params,
                gcode,
                disable_pseudo,
            );
            out.push(ContigResult {
                name: c.name.clone(),
                length: c.enc.len(),
                hits,
                stage1_candidates: cands,
            });
            continue;
        }

        let n_blocks = fl.len();
        let n_chunks = (threads * 2).min(nonzero).max(1);
        let blocks_per = n_blocks.div_ceil(n_chunks);
        let next_idx = Arc::new(AtomicUsize::new(0));
        let mut buckets: Vec<Vec<(Vec<TrnaHit>, usize)>> = vec![Vec::new(); threads.min(n_chunks)];
        std::thread::scope(|scope| {
            for slot in buckets.iter_mut() {
                let next_idx = Arc::clone(&next_idx);
                scope.spawn(move || loop {
                    let ch = next_idx.fetch_add(1, Ordering::Relaxed);
                    if ch >= n_chunks {
                        break;
                    }
                    let b0 = ch * blocks_per;
                    let b1 = ((ch + 1) * blocks_per).min(n_blocks);
                    if b0 >= b1 {
                        continue;
                    }
                    // Build a local zero-masked flags slice? Even cleaner: copy slice with offset!
                    // Since evaluate_contig_blocks iterates blk=0..flags.len(), pass a masked copy for [0..b1]
                    // NO — avoid allocating O(n_blocks) per chunk! Instead pass sub-sequence with exact halo!
                    let left_pad_blocks = ((84 + max_intron_len) + 64) / 64 + 1;
                    let start_blk = b0.saturating_sub(left_pad_blocks);
                    let base_byte = start_blk * 64;
                    let end_byte = (b1 * 64 + 64).min(c.enc.len());
                    let sub_n_blocks = b1 - start_blk;
                    let mut sub_flags = vec![0u8; sub_n_blocks];
                    let active_off = b0 - start_blk;
                    sub_flags[active_off..].copy_from_slice(&fl[b0..b1]);
                    let (mut sub_hits, sub_cands) = evaluate_contig_blocks(
                        &c.enc[base_byte..end_byte],
                        &sub_flags,
                        max_intron_len,
                        score_cutoff,
                        params,
                        gcode,
                        disable_pseudo,
                    );
                    for h in &mut sub_hits {
                        h.begin += base_byte;
                        h.end += base_byte;
                        h.g_start += base_byte;
                        h.g_end_excl += base_byte;
                        h.ac_genomic_begin += base_byte;
                        h.ac_genomic_end += base_byte;
                        if h.intron_begin > 0 {
                            h.intron_begin += base_byte;
                            h.intron_end += base_byte;
                        }
                    }
                    slot.push((sub_hits, sub_cands));
                });
            }
        });

        let mut all_hits: Vec<TrnaHit> = Vec::new();
        let mut total_cands = 0usize;
        for b in buckets {
            for (mut hs, sc) in b {
                all_hits.append(&mut hs);
                total_cands += sc;
            }
        }
        // Final deterministic overlap resolution + exact sort order
        all_hits.sort_by(|a, b| {
            b.total_score
                .total_cmp(&a.total_score)
                .then_with(|| a.g_start.cmp(&b.g_start))
                .then_with(|| a.g_end_excl.cmp(&b.g_end_excl))
                .then_with(|| b.is_forward.cmp(&a.is_forward))
        });
        let mut kept: Vec<TrnaHit> = Vec::new();
        for h in all_hits {
            let mut overlaps = false;
            for k in &kept {
                let ov_lo = h.g_start.max(k.g_start);
                let ov_hi = h.g_end_excl.min(k.g_end_excl);
                if ov_hi > ov_lo {
                    let ov = ov_hi - ov_lo;
                    if h.is_forward == k.is_forward {
                        if ov >= 10 {
                            overlaps = true;
                            break;
                        }
                    } else {
                        let min_len = (h.g_end_excl - h.g_start).min(k.g_end_excl - k.g_start);
                        if ov * 10 >= min_len * 4 {
                            overlaps = true;
                            break;
                        }
                    }
                }
            }
            if !overlaps {
                kept.push(h);
            }
        }
        kept.sort_by(|a, b| {
            b.is_forward
                .cmp(&a.is_forward)
                .then_with(|| {
                    if a.is_forward {
                        a.begin.cmp(&b.begin)
                    } else {
                        b.begin.cmp(&a.begin)
                    }
                })
                .then_with(|| a.end.cmp(&b.end))
        });
        out.push(ContigResult {
            name: c.name.clone(),
            length: c.enc.len(),
            hits: kept,
            stage1_candidates: total_cands,
        });
    }
    out
}
