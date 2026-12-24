//! End-to-end streaming PEAR engine: empirical base frequency pass,
//! deterministic multi-threaded CPU SIMD / optional dual-CUDA GPU execution,
//! and PEAR-compatible outputs & stdout summary.

use crate::align::{finalize_slice_gpu, process_slice_cpu, PackedGpuBatch, WorkerOutputs};
use crate::cli::{Config, DeviceMode};
use crate::cuda::{CudaBackend, PearCudaParams};
use crate::fastq::{FastqBatch, FastqReader};
use crate::simd::{build_align_config_c, init_simd};
use crate::stats::PearTables;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

pub struct RunSummary {
    pub total_reads: u64,
    pub assembled: u64,
    pub discarded: u64,
    pub unassembled: u64,
    pub base_freqs: [f64; 4],
    pub uncalled_bases: u64,
    pub backend_label: String,
    pub assembled_path: PathBuf,
    pub discarded_path: PathBuf,
    pub unassembled_fwd_path: PathBuf,
    pub unassembled_rev_path: PathBuf,
}

fn format_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, &b) in bytes.iter().enumerate() {
        if idx > 0 && (bytes.len() - idx) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn compute_empirical_freqs(cfg: &Config) -> Result<([f64; 4], u64), String> {
    if !cfg.use_empirical_freqs {
        return Ok(([0.25, 0.25, 0.25, 0.25], 0));
    }
    let mut c1 = [0u64; 5];
    let mut c2 = [0u64; 5];
    let (res1, res2) = if cfg.threads >= 2 {
        std::thread::scope(|s| {
            let h1 = s.spawn(|| FastqReader::count_bases_file(&cfg.forward_fastq, &mut c1));
            let r2 = FastqReader::count_bases_file(&cfg.reverse_fastq, &mut c2);
            let r1 = h1.join().unwrap();
            (r1, r2)
        })
    } else {
        let r1 = FastqReader::count_bases_file(&cfg.forward_fastq, &mut c1);
        let r2 = FastqReader::count_bases_file(&cfg.reverse_fastq, &mut c2);
        (r1, r2)
    };
    let n1 = res1?;
    let n2 = res2?;
    if n1 != n2 {
        return Err(format!(
            "read count mismatch between forward ({n1}) and reverse ({n2}) FASTQ files"
        ));
    }
    let counts = [
        c1[0] + c2[0],
        c1[1] + c2[1],
        c1[2] + c2[2],
        c1[3] + c2[3],
        c1[4] + c2[4],
    ];

    let total_acgt = counts[0] + counts[1] + counts[2] + counts[3];
    let freqs = if total_acgt == 0 {
        [0.25, 0.25, 0.25, 0.25]
    } else {
        let denom = total_acgt as f64;
        [
            counts[0] as f64 / denom,
            counts[1] as f64 / denom,
            counts[2] as f64 / denom,
            counts[3] as f64 / denom,
        ]
    };
    Ok((freqs, counts[4]))
}

pub fn run(cfg: &Config) -> Result<RunSummary, String> {
    let simd_name = init_simd(cfg.simd);

    // NEVER touch CUDA/dlopen when --device cpu (default)!
    let mut cuda_backend: Option<CudaBackend> = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(
            CudaBackend::try_load(cfg.cuda_device)
                .map_err(|e| format!("--device gpu requested but CUDA init failed: {e}"))?,
        ),
        DeviceMode::Auto => CudaBackend::try_load(cfg.cuda_device).ok(),
    };

    let backend_label = if let Some(ref cb) = cuda_backend {
        format!(
            "CUDA ({}, sm_{}{}, {}) + CPU {}",
            cb.device_name, cb.cc_major, cb.cc_minor, cb.lib_path, simd_name
        )
    } else {
        format!("CPU ({simd_name})")
    };

    let prefix_str = cfg.output_prefix.to_string_lossy();
    let assembled_path = PathBuf::from(format!("{prefix_str}.assembled.fastq"));
    let discarded_path = PathBuf::from(format!("{prefix_str}.discarded.fastq"));
    let unassembled_fwd_path = PathBuf::from(format!("{prefix_str}.unassembled.forward.fastq"));
    let unassembled_rev_path = PathBuf::from(format!("{prefix_str}.unassembled.reverse.fastq"));

    // Verify inputs exist & pass 1 empirical frequencies
    let (base_freqs, uncalled_bases) = compute_empirical_freqs(cfg)?;

    let tables = PearTables::build(
        cfg.score_method,
        cfg.p_value,
        base_freqs,
        cfg.nbase_match,
    );

    if let Some(ref mut cb) = cuda_backend {
        cb.set_tables(&tables)?;
    }

    let aln_cfg = build_align_config_c(
        &tables,
        cfg.min_overlap,
        cfg.min_assembly_length,
        cfg.max_assembly_length,
        cfg.score_method,
        cfg.test_method,
        cfg.p_value,
    );

    let cuda_params = PearCudaParams {
        min_overlap: cfg.min_overlap as i32,
        min_asm_len: cfg.min_assembly_length as i32,
        max_asm_len: cfg.max_assembly_length as i32,
        score_method: cfg.score_method,
        test_method: cfg.test_method,
        p_test_enabled: if cfg.p_value < 0.999999 { 1 } else { 0 },
        nbase_match: if cfg.nbase_match { 1 } else { 0 },
        crit_len: tables.oes_crit_scaled.len() as i32,
    };

    let mut out_asm = BufWriter::with_capacity(
        524_288,
        File::create(&assembled_path)
            .map_err(|e| format!("failed to create {}: {e}", assembled_path.display()))?,
    );
    let mut out_disc = BufWriter::with_capacity(
        262_144,
        File::create(&discarded_path)
            .map_err(|e| format!("failed to create {}: {e}", discarded_path.display()))?,
    );
    let mut out_ufwd = BufWriter::with_capacity(
        262_144,
        File::create(&unassembled_fwd_path)
            .map_err(|e| format!("failed to create {}: {e}", unassembled_fwd_path.display()))?,
    );
    let mut out_urev = BufWriter::with_capacity(
        262_144,
        File::create(&unassembled_rev_path)
            .map_err(|e| format!("failed to create {}: {e}", unassembled_rev_path.display()))?,
    );

    let mut r1 = FastqReader::open(&cfg.forward_fastq)
        .map_err(|e| format!("failed to open {}: {e}", cfg.forward_fastq.display()))?;
    let mut r2 = FastqReader::open(&cfg.reverse_fastq)
        .map_err(|e| format!("failed to open {}: {e}", cfg.reverse_fastq.display()))?;

    let batch_cap = if cuda_backend.is_some() {
        65_536usize
    } else {
        (cfg.threads * 4096).clamp(8192, 65_536)
    };
    let mut b1 = FastqBatch::with_capacity(batch_cap);
    let mut b2 = FastqBatch::with_capacity(batch_cap);
    let mut packed_gpu = if cuda_backend.is_some() {
        Some(PackedGpuBatch::with_capacity(batch_cap))
    } else {
        None
    };

    let n_threads = cfg.threads.max(1);
    let mut worker_outs: Vec<WorkerOutputs> =
        (0..n_threads).map(|_| WorkerOutputs::default()).collect();

    let mut total_reads = 0u64;
    let mut assembled = 0u64;
    let mut discarded = 0u64;
    let mut unassembled = 0u64;

    loop {
        let (n1, n2) = if n_threads >= 2 {
            let (res1, res2) = std::thread::scope(|s| {
                let h1 = s.spawn(|| r1.read_batch(&mut b1, batch_cap));
                let r2_res = r2.read_batch(&mut b2, batch_cap);
                let r1_res = h1.join().unwrap();
                (r1_res, r2_res)
            });
            (res1?, res2?)
        } else {
            (r1.read_batch(&mut b1, batch_cap)?, r2.read_batch(&mut b2, batch_cap)?)
        };
        if n1 != n2 {
            return Err(format!(
                "read count mismatch between forward and reverse FASTQ files (batch had {n1} vs {n2} reads)"
            ));
        }
        if n1 == 0 {
            break;
        }
        total_reads += n1 as u64;

        if let (Some(ref mut cb), Some(ref mut pg)) = (&mut cuda_backend, &mut packed_gpu) {
            pg.pack(cfg, &b1, &b2);
            cb.align_batch(
                &pg.r1_seq,
                &pg.r1_qual,
                &pg.r1_off,
                &pg.r1_len,
                &pg.r2_seq,
                &pg.r2_qual,
                &pg.r2_off,
                &pg.r2_len,
                &cuda_params,
                &mut pg.results,
            )?;

            if n_threads == 1 || n1 < 1024 {
                finalize_slice_gpu(cfg, &b1, &b2, pg, 0, n1, &mut worker_outs[0]);
                write_worker_out(&worker_outs[0], &mut out_asm, &mut out_disc, &mut out_ufwd, &mut out_urev)?;
                assembled += worker_outs[0].assembled_cnt;
                discarded += worker_outs[0].discarded_cnt;
                unassembled += worker_outs[0].unassembled_cnt;
            } else {
                let chunk = (n1 + n_threads - 1) / n_threads;
                let pg_ref: &PackedGpuBatch = pg;
                std::thread::scope(|s| {
                    for (tid, wout) in worker_outs.iter_mut().enumerate() {
                        let start = (tid * chunk).min(n1);
                        let end = ((tid + 1) * chunk).min(n1);
                        let b1_ref = &b1;
                        let b2_ref = &b2;
                        s.spawn(move || {
                            finalize_slice_gpu(cfg, b1_ref, b2_ref, pg_ref, start, end, wout);
                        });
                    }
                });
                for wout in &worker_outs {
                    write_worker_out(wout, &mut out_asm, &mut out_disc, &mut out_ufwd, &mut out_urev)?;
                    assembled += wout.assembled_cnt;
                    discarded += wout.discarded_cnt;
                    unassembled += wout.unassembled_cnt;
                }
            }
        } else if n_threads == 1 || n1 < 512 {
            process_slice_cpu(cfg, &aln_cfg, &b1, &b2, 0, n1, &mut worker_outs[0]);
            write_worker_out(&worker_outs[0], &mut out_asm, &mut out_disc, &mut out_ufwd, &mut out_urev)?;
            assembled += worker_outs[0].assembled_cnt;
            discarded += worker_outs[0].discarded_cnt;
            unassembled += worker_outs[0].unassembled_cnt;
        } else {
            let chunk = (n1 + n_threads - 1) / n_threads;
            let aln_cfg_ref = &aln_cfg;
            std::thread::scope(|s| {
                for (tid, wout) in worker_outs.iter_mut().enumerate() {
                    let start = (tid * chunk).min(n1);
                    let end = ((tid + 1) * chunk).min(n1);
                    let b1_ref = &b1;
                    let b2_ref = &b2;
                    s.spawn(move || {
                        process_slice_cpu(cfg, aln_cfg_ref, b1_ref, b2_ref, start, end, wout);
                    });
                }
            });
            for wout in &worker_outs {
                write_worker_out(wout, &mut out_asm, &mut out_disc, &mut out_ufwd, &mut out_urev)?;
                assembled += wout.assembled_cnt;
                discarded += wout.discarded_cnt;
                unassembled += wout.unassembled_cnt;
            }
        }
    }

    out_asm.flush().map_err(|e| format!("flush error: {e}"))?;
    out_disc.flush().map_err(|e| format!("flush error: {e}"))?;
    out_ufwd.flush().map_err(|e| format!("flush error: {e}"))?;
    out_urev.flush().map_err(|e| format!("flush error: {e}"))?;

    let summary = RunSummary {
        total_reads,
        assembled,
        discarded,
        unassembled,
        base_freqs,
        uncalled_bases,
        backend_label,
        assembled_path,
        discarded_path,
        unassembled_fwd_path,
        unassembled_rev_path,
    };
    print_summary(cfg, &summary);
    Ok(summary)
}

fn write_worker_out(
    w: &WorkerOutputs,
    out_asm: &mut BufWriter<File>,
    out_disc: &mut BufWriter<File>,
    out_ufwd: &mut BufWriter<File>,
    out_urev: &mut BufWriter<File>,
) -> Result<(), String> {
    if !w.assembled_buf.is_empty() {
        out_asm
            .write_all(&w.assembled_buf)
            .map_err(|e| format!("write error: {e}"))?;
    }
    if !w.discarded_buf.is_empty() {
        out_disc
            .write_all(&w.discarded_buf)
            .map_err(|e| format!("write error: {e}"))?;
    }
    if !w.unassembled_fwd_buf.is_empty() {
        out_ufwd
            .write_all(&w.unassembled_fwd_buf)
            .map_err(|e| format!("write error: {e}"))?;
    }
    if !w.unassembled_rev_buf.is_empty() {
        out_urev
            .write_all(&w.unassembled_rev_buf)
            .map_err(|e| format!("write error: {e}"))?;
    }
    Ok(())
}

fn print_summary(cfg: &Config, s: &RunSummary) {
    let score_name = match cfg.score_method {
        1 => "OES",
        3 => "No quality score",
        _ => "Scaled score",
    };
    let stat_name = match cfg.test_method {
        2 => "m.a.p.",
        _ => "OES",
    };
    let max_asm = if cfg.max_assembly_length == 0 {
        999999
    } else {
        cfg.max_assembly_length
    };
    let denom = if s.total_reads == 0 {
        1.0
    } else {
        s.total_reads as f64
    };
    let pct_asm = (s.assembled as f64) * 100.0 / denom;
    let pct_disc = (s.discarded as f64) * 100.0 / denom;
    let pct_un = (s.unassembled as f64) * 100.0 / denom;

    println!("pear-fast v0.1.0 (PEAR v0.9.2 compatible)");
    println!();
    println!("Citation - PEAR: a fast and accurate Illumina Paired-End reAd mergeR");
    println!("Zhang et al (2014) Bioinformatics 30(5): 614-620 | doi:10.1093/bioinformatics/btt593");
    println!();
    println!("Forward reads file.................: {}", cfg.forward_fastq.display());
    println!("Reverse reads file.................: {}", cfg.reverse_fastq.display());
    println!("PHRED..............................: {}", cfg.phred_base);
    println!(
        "Using empirical frequencies........: {}",
        if cfg.use_empirical_freqs { "YES" } else { "NO" }
    );
    println!("Statistical method.................: {stat_name}");
    println!("Maximum assembly length............: {max_asm}");
    println!("Minimum assembly length............: {}", cfg.min_assembly_length);
    println!("p-value............................: {:.6}", cfg.p_value);
    println!("Quality score threshold (trimming).: {}", cfg.quality_threshold);
    println!("Minimum read size after trimming...: {}", cfg.min_trim_length);
    println!("Maximal ratio of uncalled bases....: {:.6}", cfg.max_uncalled_base);
    println!("Minimum overlap....................: {}", cfg.min_overlap);
    println!("Scoring method.....................: {score_name}");
    println!("Threads............................: {}", cfg.threads);
    println!("Backend............................: {}", s.backend_label);
    println!();
    println!("Allocating memory..................: {} bytes", format_commas(cfg.memory_bytes));
    if cfg.use_empirical_freqs {
        println!("Computing empirical frequencies....: DONE");
        println!("  A: {:.6}", s.base_freqs[0]);
        println!("  C: {:.6}", s.base_freqs[1]);
        println!("  G: {:.6}", s.base_freqs[2]);
        println!("  T: {:.6}", s.base_freqs[3]);
        println!("  {} uncalled bases", s.uncalled_bases);
    }
    println!();
    println!(
        "Assembled reads ...................: {} / {} ({:.3}%)",
        format_commas(s.assembled),
        format_commas(s.total_reads),
        pct_asm
    );
    println!(
        "Discarded reads ...................: {} / {} ({:.3}%)",
        format_commas(s.discarded),
        format_commas(s.total_reads),
        pct_disc
    );
    println!(
        "Not assembled reads ...............: {} / {} ({:.3}%)",
        format_commas(s.unassembled),
        format_commas(s.total_reads),
        pct_un
    );
    println!("Assembled reads file...............: {}", s.assembled_path.display());
    println!("Discarded reads file...............: {}", s.discarded_path.display());
    println!("Unassembled forward reads file.....: {}", s.unassembled_fwd_path.display());
    println!("Unassembled reverse reads file.....: {}", s.unassembled_rev_path.display());
}
