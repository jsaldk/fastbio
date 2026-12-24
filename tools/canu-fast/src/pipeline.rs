use std::fs;
use std::time::Instant;

use crate::assemble::{assemble_reads, compute_contiguity, write_gfa};
use crate::cli::{Config, StageMode};
use crate::correct::correct_reads;
use crate::io::{read_reads, write_fasta, write_fasta_gz};
use crate::overlap::{find_overlaps, OverlapParams};
use crate::seq::Read;
use crate::simd;
use crate::trim::trim_reads;

pub fn run_pipeline(cfg: &Config) -> Result<(), String> {
    let t_total = Instant::now();
    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("failed to create output dir '{}': {e}", cfg.out_dir.display()))?;

    let active_simd = simd::backend_name(cfg.simd);
    eprintln!(
        "[canu-fast] v0.1.0 prefix={} out={} genomeSize={} threads={} simd={} device={:?}",
        cfg.prefix,
        cfg.out_dir.display(),
        cfg.genome_size,
        cfg.threads,
        active_simd,
        cfg.device
    );

    // 1. Load input reads.
    let t0 = Instant::now();
    let mut reads: Vec<Read> = Vec::new();
    let mut is_nanopore = false;
    let mut inputs_are_raw = true;
    for inp in &cfg.inputs {
        if inp.tech.is_nanopore() {
            is_nanopore = true;
        }
        if !inp.tech.is_raw() {
            inputs_are_raw = false;
        }
        let part = read_reads(&inp.path, cfg.simd, 200)?;
        reads.extend(part);
    }
    if reads.is_empty() {
        return Err("no reads loaded from input files".into());
    }
    let total_in_bp: u64 = reads.iter().map(|r| r.len() as u64).sum();
    eprintln!(
        "[canu-fast] loaded {} reads ({} bp, {:.1}x) in {:.3}s",
        reads.len(),
        total_in_bp,
        total_in_bp as f64 / cfg.genome_size as f64,
        t0.elapsed().as_secs_f64()
    );

    let do_correct = matches!(cfg.stage, StageMode::All | StageMode::CorrectOnly) && inputs_are_raw;
    let do_trim = matches!(cfg.stage, StageMode::All | StageMode::TrimOnly | StageMode::TrimAssemble);
    let do_assemble = matches!(cfg.stage, StageMode::All | StageMode::AssembleOnly | StageMode::TrimAssemble);

    let ext = if cfg.gzip_outputs { "fasta.gz" } else { "fasta" };
    let cor_path = cfg.out_dir.join(format!("{}.correctedReads.{ext}", cfg.prefix));
    let trim_path = cfg.out_dir.join(format!("{}.trimmedReads.{ext}", cfg.prefix));
    let utg_path = cfg.out_dir.join(format!("{}.unitigs.fasta", cfg.prefix));
    let ctg_path = cfg.out_dir.join(format!("{}.contigs.fasta", cfg.prefix));
    let gfa_path = cfg.out_dir.join(format!("{}.gfa", cfg.prefix));

    // 2. Correction stage.
    let corrected_reads = if do_correct {
        let tc = Instant::now();
        let params = OverlapParams::for_correction(is_nanopore, cfg.min_overlap_length);
        let (ovls, ost) = find_overlaps(&reads, params, cfg.threads, cfg.simd, cfg.device);
        let t_ovl = tc.elapsed().as_secs_f64();
        eprintln!(
            "[canu-fast] correct-overlap: {} overlaps (cuda={} cands={} dev={:?} vram={:?}/{:?} MiB) in {:.3}s",
            ost.num_overlaps,
            ost.cuda_used,
            ost.cuda_candidates,
            ost.cuda_device,
            ost.cuda_vram_used_mib,
            ost.cuda_vram_total_mib,
            t_ovl
        );
        let max_partners = cfg.cor_out_coverage.min(32).max(16);
        let t_con = Instant::now();
        let (cor, cst) = correct_reads(&reads, &ovls, is_nanopore, max_partners, cfg.threads, cfg.simd);
        eprintln!(
            "[canu-fast] correct-consensus: {} reads ({} -> {} bp, avg_partners={:.1}) in {:.3}s",
            cst.corrected_reads,
            cst.total_input_bp,
            cst.total_output_bp,
            cst.avg_partners,
            t_con.elapsed().as_secs_f64()
        );
        write_reads(&cor_path, &cor, cfg.gzip_outputs)?;
        cor
    } else {
        reads
    };

    if matches!(cfg.stage, StageMode::CorrectOnly) {
        eprintln!("[canu-fast] done (correct-only) in {:.3}s", t_total.elapsed().as_secs_f64());
        return Ok(());
    }

    // 3. Trimming stage.
    let trimmed_reads = if do_trim {
        let tt = Instant::now();
        let params = OverlapParams::for_trimming(cfg.min_overlap_length);
        let (ovls, ost) = find_overlaps(&corrected_reads, params, cfg.threads, cfg.simd, cfg.device);
        let (trimmed, tst) = trim_reads(&corrected_reads, &ovls, cfg.min_read_length, 2);
        eprintln!(
            "[canu-fast] trim: {} overlaps, {} -> {} reads ({} -> {} bp) in {:.3}s",
            ost.num_overlaps,
            tst.input_reads,
            tst.output_reads,
            tst.total_input_bp,
            tst.total_output_bp,
            tt.elapsed().as_secs_f64()
        );
        write_reads(&trim_path, &trimmed, cfg.gzip_outputs)?;
        trimmed
    } else {
        corrected_reads
    };

    if matches!(cfg.stage, StageMode::TrimOnly) {
        eprintln!("[canu-fast] done (trim-only) in {:.3}s", t_total.elapsed().as_secs_f64());
        return Ok(());
    }

    // 4. Assembly stage.
    if do_assemble {
        let ta = Instant::now();
        let params = OverlapParams::for_assembly(cfg.min_overlap_length);
        let (ovls, ost) = find_overlaps(&trimmed_reads, params, cfg.threads, cfg.simd, cfg.device);
        let res = assemble_reads(&trimmed_reads, &ovls, params.max_overhang, cfg.simd);

        let utg_reads: Vec<Read> = res
            .unitigs
            .iter()
            .map(|u| Read {
                id: u.id.clone(),
                seq: u.seq.clone(),
            })
            .collect();
        write_fasta(&utg_path, &utg_reads, 80)?;
        write_fasta(&ctg_path, &res.contigs, 80)?;
        write_gfa(&gfa_path, &res)?;

        let (nc, total_bp, largest, n50) = compute_contiguity(&res.contigs);
        eprintln!(
            "[canu-fast] assemble: {} overlaps, contained={}, edges={}->{}, unitigs={}, contigs={}, total={} bp, largest={} bp, N50={} bp, links={} in {:.3}s",
            ost.num_overlaps,
            res.num_contained,
            res.num_edges_raw,
            res.num_edges_reduced,
            res.unitigs.len(),
            nc,
            total_bp,
            largest,
            n50,
            res.links.len(),
            ta.elapsed().as_secs_f64()
        );
    }

    eprintln!("[canu-fast] done in {:.3}s", t_total.elapsed().as_secs_f64());
    Ok(())
}

fn write_reads(path: &std::path::Path, reads: &[Read], gz: bool) -> Result<(), String> {
    if gz {
        write_fasta_gz(path, reads, 80)
    } else {
        write_fasta(path, reads, 80)
    }
}
