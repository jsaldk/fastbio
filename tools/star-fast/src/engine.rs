//! Main execution engine for `genomeGenerate` and `alignReads` (1-pass & 2-pass,
//! pure CPU default + optional GPU batch seeding with 100% byte-exact CPU==GPU parity).

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::align::{self, AlignScratch, ReadResult};
use crate::bam::{
    build_records_for_pe, build_records_for_se, build_sam_header, format_sam_pe_direct,
    format_sam_record, format_sam_se_direct, write_bam_header, write_bam_record, AlignRecord,
};
use crate::cli::{Config, DeviceMode, OutStd, RunMode, SamFormat, SamSort, TwoPassMode};
use crate::counts::ChunkAccum;
use crate::cuda::{CudaBackend, CudaSeed};
use crate::gzip::BgzfWriter;
use crate::index::{self, GenomeIndex};
use crate::seq::{FastxReader, ReadRecord};
use crate::simd;

const MAX_SEEDS_PER_READ: usize = 32;
const BATCH_SIZE: usize = 32_768;

fn format_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Clean compact UTC timestamp without external chrono crate
    let days = secs / 86400;
    let rem = secs % 86400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    format!("Day{days} {hh:02}:{mm:02}:{ss:02}")
}

fn ensure_prefix_parent(prefix: &str) -> Result<(), String> {
    if prefix.ends_with('/') {
        fs::create_dir_all(prefix)
            .map_err(|e| format!("failed to create output dir '{prefix}': {e}"))?;
    } else if let Some(parent) = Path::new(prefix).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir '{}': {e}", parent.display()))?;
        }
    }
    Ok(())
}

pub fn run(cfg: &Config) -> Result<(), String> {
    match cfg.run_mode {
        RunMode::GenomeGenerate => run_genome_generate(cfg),
        RunMode::AlignReads => run_align_reads(cfg),
    }
}

fn run_genome_generate(cfg: &Config) -> Result<(), String> {
    let t0 = Instant::now();
    let start_ts = format_timestamp();
    if cfg.out_std == OutStd::Log {
        println!("{start_ts} ..... started star-fast genomeGenerate");
    }
    let idx = index::build_and_save_index(cfg)?;
    let elapsed = t0.elapsed().as_secs_f64();
    let end_ts = format_timestamp();
    if cfg.out_std == OutStd::Log {
        println!(
            "{end_ts} ..... finished genomeGenerate in {:.3}s ({} chroms, {} bp, k={}, {} sjs, {} genes, SIMD={})",
            elapsed,
            idx.chroms.len(),
            idx.chroms.iter().map(|c| c.len as u64).sum::<u64>(),
            idx.k_bases,
            idx.sjs.len(),
            idx.genes.len(),
            simd::isa_name()
        );
    }
    Ok(())
}

fn resolve_read_path(cfg: &Config, raw: &str) -> PathBuf {
    if cfg.read_files_prefix.is_empty() {
        PathBuf::from(raw)
    } else {
        PathBuf::from(format!("{}{raw}", cfg.read_files_prefix))
    }
}

fn run_align_reads(cfg: &Config) -> Result<(), String> {
    ensure_prefix_parent(&cfg.out_file_name_prefix)?;
    let job_start_ts = format_timestamp();
    let t_job = Instant::now();

    let mut log_out = String::new();
    log_out.push_str(&format!(
        "star-fast 0.3.0 (STAR 2.7.1a drop-in)\ncommand: {}\nSIMD ISA: {}\n",
        cfg.raw_cmdline,
        simd::isa_name()
    ));

    if cfg.out_std == OutStd::Log {
        println!("{job_start_ts} ..... started star-fast run");
        println!("{job_start_ts} ..... loading genome");
    }
    let mut idx = index::load_index(Path::new(&cfg.genome_dir))?;

    // Optional GPU initialization: NEVER touches CUDA/dlopen in default `--device cpu`!
    let mut cuda: Option<CudaBackend> = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            let mut b = CudaBackend::try_load(cfg.gpu_device)?;
            b.upload_index(&idx.genome, &idx.sa, &idx.sa_index, idx.k_bases)?;
            log_out.push_str(&format!(
                "GPU enabled: {} (CC {}.{}, {:.2} GiB, lib={})\n",
                b.device_name,
                b.cc_major,
                b.cc_minor,
                b.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                b.lib_path
            ));
            Some(b)
        }
        DeviceMode::Auto => match CudaBackend::try_load(cfg.gpu_device) {
            Ok(mut b) => {
                if b.upload_index(&idx.genome, &idx.sa, &idx.sa_index, idx.k_bases)
                    .is_ok()
                {
                    log_out.push_str(&format!(
                        "GPU auto-enabled: {} (CC {}.{}, lib={})\n",
                        b.device_name, b.cc_major, b.cc_minor, b.lib_path
                    ));
                    Some(b)
                } else {
                    None
                }
            }
            Err(_) => {
                log_out.push_str("GPU auto-detect: no GPU available, using pure CPU SIMD\n");
                None
            }
        },
    };

    // Pass 1 for `--twopassMode Basic`
    if cfg.twopass_mode == TwoPassMode::Basic {
        if cfg.out_std == OutStd::Log {
            println!("{} ..... started 1st pass mapping", format_timestamp());
        }
        let pass1_limit = if cfg.twopass1_reads_n >= 0 {
            cfg.twopass1_reads_n
        } else {
            cfg.read_map_number
        };
        let (acc1, _) = execute_mapping_pass(&idx, cfg, cuda.as_mut(), pass1_limit, false)?;
        let novel_sjs = acc1.pass1_novel_sjs(cfg);
        idx.insert_twopass_junctions(&novel_sjs);
        log_out.push_str(&format!(
            "2-pass mode: discovered {} junctions in pass 1\n",
            novel_sjs.len()
        ));
    }

    let map_start_ts = format_timestamp();
    let t_map = Instant::now();
    if cfg.out_std == OutStd::Log {
        println!("{map_start_ts} ..... started mapping");
    }

    let (accum, _) = execute_mapping_pass(&idx, cfg, cuda.as_mut(), cfg.read_map_number, true)?;

    let map_secs = t_map.elapsed().as_secs_f64();
    let end_ts = format_timestamp();
    if cfg.out_std == OutStd::Log {
        println!("{end_ts} ..... finished mapping");
    }

    // Write SJ.out.tab
    let sj_path = PathBuf::from(format!("{}SJ.out.tab", cfg.out_file_name_prefix));
    accum.write_sj_out_tab(&idx, cfg, &sj_path)?;

    // Write ReadsPerGene.out.tab if requested
    if cfg.quant_gene_counts {
        let rpg_path = PathBuf::from(format!("{}ReadsPerGene.out.tab", cfg.out_file_name_prefix));
        accum.write_reads_per_gene(&idx, &rpg_path)?;
    }

    // Write Log.final.out, Log.out, Log.progress.out
    let lf_path = PathBuf::from(format!("{}Log.final.out", cfg.out_file_name_prefix));
    accum.write_log_final(&lf_path, &job_start_ts, &map_start_ts, &end_ts, map_secs)?;

    log_out.push_str(&format!(
        "Finished in {:.3}s (mapping {:.3}s), input_reads={}, unique={}, multi={}\n",
        t_job.elapsed().as_secs_f64(),
        map_secs,
        accum.stats.input_reads,
        accum.stats.unique_reads,
        accum.stats.multi_reads
    ));
    let _ = fs::write(format!("{}Log.out", cfg.out_file_name_prefix), &log_out);
    let _ = fs::write(
        format!("{}Log.progress.out", cfg.out_file_name_prefix),
        format!(
            "Time\tSpeed\tRead\tReadLen\tMapped\tMappedLen\n{end_ts}\t{:.2}\t{}\t{}\t{:.2}%\t{:.2}\n",
            if map_secs > 1e-6 {
                (accum.stats.input_reads as f64 / 1e6) / (map_secs / 3600.0)
            } else {
                0.0
            },
            accum.stats.input_reads,
            if accum.stats.input_reads > 0 {
                accum.stats.total_input_bases / accum.stats.input_reads
            } else {
                0
            },
            100.0 * (accum.stats.unique_reads as f64) / (accum.stats.input_reads.max(1) as f64),
            if accum.stats.unique_reads > 0 {
                accum.stats.unique_mapped_bases as f64 / accum.stats.unique_reads as f64
            } else {
                0.0
            }
        ),
    );

    if cfg.out_std == OutStd::Log {
        println!("{end_ts} ..... finished successfully");
    }
    Ok(())
}

enum AlignSink {
    None,
    SamUnsorted(BufWriter<Box<dyn Write>>),
    BamUnsorted(BgzfWriter<Box<dyn Write>>),
    CollectForSort(Vec<AlignRecord>),
}

impl AlignSink {
    fn open(idx: &GenomeIndex, cfg: &Config) -> Result<Self, String> {
        if cfg.out_sam_format == SamFormat::None {
            return Ok(AlignSink::None);
        }
        if cfg.out_sam_sort == SamSort::SortedByCoordinate {
            return Ok(AlignSink::CollectForSort(Vec::new()));
        }
        match cfg.out_sam_format {
            SamFormat::Sam => {
                let w: Box<dyn Write> = if cfg.out_std == OutStd::Sam {
                    Box::new(io::stdout())
                } else {
                    let p = format!("{}Aligned.out.sam", cfg.out_file_name_prefix);
                    let f = File::create(&p)
                        .map_err(|e| format!("failed to create '{p}': {e}"))?;
                    Box::new(f)
                };
                let mut bw = BufWriter::with_capacity(1 << 20, w);
                let hdr = build_sam_header(idx, cfg);
                bw.write_all(hdr.as_bytes())
                    .map_err(|e| format!("failed to write SAM header: {e}"))?;
                Ok(AlignSink::SamUnsorted(bw))
            }
            SamFormat::Bam => {
                let w: Box<dyn Write> = if cfg.out_std == OutStd::BamUnsorted {
                    Box::new(io::stdout())
                } else {
                    let p = format!("{}Aligned.out.bam", cfg.out_file_name_prefix);
                    let f = File::create(&p)
                        .map_err(|e| format!("failed to create '{p}': {e}"))?;
                    Box::new(f)
                };
                let mut bgzf = BgzfWriter::new(w);
                write_bam_header(&mut bgzf, idx, cfg)
                    .map_err(|e| format!("failed to write BAM header: {e}"))?;
                Ok(AlignSink::BamUnsorted(bgzf))
            }
            SamFormat::None => Ok(AlignSink::None),
        }
    }

    fn write_sam_text(&mut self, text: &str) -> Result<(), String> {
        if let AlignSink::SamUnsorted(bw) = self {
            bw.write_all(text.as_bytes())
                .map_err(|e| format!("SAM write error: {e}"))?;
        }
        Ok(())
    }

    fn push_records(&mut self, idx: &GenomeIndex, cfg: &Config, recs: Vec<AlignRecord>) -> Result<(), String> {
        match self {
            AlignSink::None => Ok(()),
            AlignSink::SamUnsorted(bw) => {
                let mut buf = String::with_capacity(recs.len() * 200);
                for r in &recs {
                    format_sam_record(idx, cfg, r, &mut buf);
                }
                bw.write_all(buf.as_bytes())
                    .map_err(|e| format!("SAM write error: {e}"))
            }
            AlignSink::BamUnsorted(bgzf) => {
                let mut scratch = Vec::with_capacity(512);
                for r in &recs {
                    write_bam_record(bgzf, cfg, r, &mut scratch)
                        .map_err(|e| format!("BAM write error: {e}"))?;
                }
                Ok(())
            }
            AlignSink::CollectForSort(all) => {
                all.extend(recs);
                Ok(())
            }
        }
    }

    fn finish(self, idx: &GenomeIndex, cfg: &Config) -> Result<(), String> {
        match self {
            AlignSink::None => Ok(()),
            AlignSink::SamUnsorted(mut bw) => {
                bw.flush().map_err(|e| format!("SAM flush error: {e}"))
            }
            AlignSink::BamUnsorted(bgzf) => {
                bgzf.finish()
                    .map(|_| ())
                    .map_err(|e| format!("BAM finish error: {e}"))
            }
            AlignSink::CollectForSort(mut recs) => {
                // Deterministic coordinate sort (unmapped at end)
                recs.sort_unstable_by(|a, b| {
                    let ka = if a.chr_idx < 0 { i32::MAX } else { a.chr_idx };
                    let kb = if b.chr_idx < 0 { i32::MAX } else { b.chr_idx };
                    ka.cmp(&kb)
                        .then_with(|| a.pos0.cmp(&b.pos0))
                        .then_with(|| a.read_order.cmp(&b.read_order))
                        .then_with(|| a.flag.cmp(&b.flag))
                });
                match cfg.out_sam_format {
                    SamFormat::Sam => {
                        let w: Box<dyn Write> = if cfg.out_std == OutStd::Sam {
                            Box::new(io::stdout())
                        } else {
                            let p = format!("{}Aligned.sortedByCoord.out.sam", cfg.out_file_name_prefix);
                            let f = File::create(&p)
                                .map_err(|e| format!("failed to create '{p}': {e}"))?;
                            Box::new(f)
                        };
                        let mut bw = BufWriter::with_capacity(1 << 20, w);
                        let hdr = build_sam_header(idx, cfg);
                        bw.write_all(hdr.as_bytes())
                            .map_err(|e| format!("SAM write error: {e}"))?;
                        let mut line = String::with_capacity(512);
                        for r in &recs {
                            line.clear();
                            format_sam_record(idx, cfg, r, &mut line);
                            bw.write_all(line.as_bytes())
                                .map_err(|e| format!("SAM write error: {e}"))?;
                        }
                        bw.flush().map_err(|e| format!("SAM flush error: {e}"))
                    }
                    SamFormat::Bam => {
                        let w: Box<dyn Write> = if cfg.out_std == OutStd::BamSortedByCoordinate {
                            Box::new(io::stdout())
                        } else {
                            let p = format!("{}Aligned.sortedByCoord.out.bam", cfg.out_file_name_prefix);
                            let f = File::create(&p)
                                .map_err(|e| format!("failed to create '{p}': {e}"))?;
                            Box::new(f)
                        };
                        let mut bgzf = BgzfWriter::new(w);
                        write_bam_header(&mut bgzf, idx, cfg)
                            .map_err(|e| format!("BAM header error: {e}"))?;
                        let mut scratch = Vec::with_capacity(512);
                        for r in &recs {
                            write_bam_record(&mut bgzf, cfg, r, &mut scratch)
                                .map_err(|e| format!("BAM write error: {e}"))?;
                        }
                        bgzf.finish()
                            .map(|_| ())
                            .map_err(|e| format!("BAM finish error: {e}"))
                    }
                    SamFormat::None => Ok(()),
                }
            }
        }
    }
}

fn execute_mapping_pass(
    idx: &GenomeIndex,
    cfg: &Config,
    mut cuda: Option<&mut CudaBackend>,
    max_reads: i64,
    emit_output: bool,
) -> Result<(ChunkAccum, ()), String> {
    let is_pe = cfg.read_files_in.len() == 2;
    let p1 = resolve_read_path(cfg, &cfg.read_files_in[0]);
    let mut r1 = FastxReader::open(
        &p1,
        &cfg.read_files_command,
        &cfg.read_name_separator,
        cfg.clip5p_nbases[0],
        cfg.clip3p_nbases[0],
        cfg.out_qs_conversion_add,
    )?;
    let mut r2 = if is_pe {
        let p2 = resolve_read_path(cfg, &cfg.read_files_in[1]);
        Some(FastxReader::open(
            &p2,
            &cfg.read_files_command,
            &cfg.read_name_separator,
            cfg.clip5p_nbases[1],
            cfg.clip3p_nbases[1],
            cfg.out_qs_conversion_add,
        )?)
    } else {
        None
    };

    let mut sink = if emit_output {
        AlignSink::open(idx, cfg)?
    } else {
        AlignSink::None
    };

    let mut unm1_w = if emit_output && cfg.out_reads_unmapped_fastx {
        let p = format!("{}Unmapped.out.mate1", cfg.out_file_name_prefix);
        Some(BufWriter::new(
            File::create(&p).map_err(|e| format!("failed to create '{p}': {e}"))?,
        ))
    } else {
        None
    };
    let mut unm2_w = if emit_output && cfg.out_reads_unmapped_fastx && is_pe {
        let p = format!("{}Unmapped.out.mate2", cfg.out_file_name_prefix);
        Some(BufWriter::new(
            File::create(&p).map_err(|e| format!("failed to create '{p}': {e}"))?,
        ))
    } else {
        None
    };

    let mut total_accum = ChunkAccum::new(idx.genes.len());
    let mut read_counter = 0u64;
    let n_threads = cfg.run_thread_n.max(1);
    let mut worker_accums: Vec<ChunkAccum> =
        (0..n_threads).map(|_| ChunkAccum::new(idx.genes.len())).collect();

    let mut batch1: Vec<ReadRecord> = Vec::with_capacity(BATCH_SIZE);
    let mut batch2: Vec<ReadRecord> = Vec::with_capacity(if is_pe { BATCH_SIZE } else { 0 });
    let mut worker_scratches: Vec<AlignScratch> = (0..n_threads).map(|_| AlignScratch::new()).collect();
    let max_sub_chunks = (n_threads * 4).max(1);
    let mut chunk_sam_texts: Vec<String> = vec![String::new(); max_sub_chunks];
    let mut chunk_records: Vec<Vec<AlignRecord>> = vec![Vec::new(); max_sub_chunks];
    let mut chunk_unm1: Vec<String> = vec![String::new(); max_sub_chunks];
    let mut chunk_unm2: Vec<String> = vec![String::new(); max_sub_chunks];

    // Reusable GPU batch buffers
    let mut gpu_seeds_buf: Vec<CudaSeed> = Vec::new();
    let mut gpu_counts_buf: Vec<u16> = Vec::new();
    let mut rc1: Vec<Vec<u8>> = Vec::new();
    let mut rc2: Vec<Vec<u8>> = Vec::new();

    loop {
        let remaining = if max_reads >= 0 {
            (max_reads as u64).saturating_sub(read_counter) as usize
        } else {
            BATCH_SIZE
        };
        let target = remaining.min(BATCH_SIZE);
        if target == 0 {
            break;
        }
        let mut batch1_len = 0usize;
        let mut batch2_len = 0usize;
        if let Some(ref mut rdr2) = r2 {
            if n_threads >= 2 {
                let (res1, res2) = std::thread::scope(|s| {
                    let b1 = &mut batch1;
                    let b2 = &mut batch2;
                    let h1 = s.spawn(|| -> Result<usize, String> {
                        let mut n = 0usize;
                        for i in 0..target {
                            if i == b1.len() {
                                b1.push(ReadRecord::default());
                            }
                            if r1.next_record_into(&mut b1[i])? {
                                n += 1;
                            } else {
                                break;
                            }
                        }
                        Ok(n)
                    });
                    let h2 = s.spawn(|| -> Result<usize, String> {
                        let mut n = 0usize;
                        for i in 0..target {
                            if i == b2.len() {
                                b2.push(ReadRecord::default());
                            }
                            if rdr2.next_record_into(&mut b2[i])? {
                                n += 1;
                            } else {
                                break;
                            }
                        }
                        Ok(n)
                    });
                    (h1.join().unwrap(), h2.join().unwrap())
                });
                batch1_len = res1?;
                batch2_len = res2?;
                if batch2_len < batch1_len {
                    return Err("paired-end R2 file ended before R1".to_string());
                }
                if batch2_len > batch1_len {
                    batch2_len = batch1_len;
                }
            } else {
                for i in 0..target {
                    if i == batch1.len() {
                        batch1.push(ReadRecord::default());
                    }
                    if r1.next_record_into(&mut batch1[i])? {
                        if i == batch2.len() {
                            batch2.push(ReadRecord::default());
                        }
                        if !rdr2.next_record_into(&mut batch2[i])? {
                            return Err("paired-end R2 file ended before R1".to_string());
                        }
                        batch1_len += 1;
                        batch2_len += 1;
                    } else {
                        break;
                    }
                }
            }
        } else {
            for i in 0..target {
                if i == batch1.len() {
                    batch1.push(ReadRecord::default());
                }
                if r1.next_record_into(&mut batch1[i])? {
                    batch1_len += 1;
                } else {
                    break;
                }
            }
        }
        let _ = batch2_len;
        if batch1_len == 0 {
            break;
        }

        let batch_n = batch1_len;
        let base_order = read_counter;
        read_counter += batch_n as u64;

        // Optional GPU batch seeding for all reads (and both mates if PE) in one kernel launch!
        let mut gpu_seeds_ready = false;
        let mut mate2_seed_offset = 0usize;

        if let Some(ref mut gpu) = cuda {
            rc1.resize_with(batch_n, Vec::new);
            if is_pe {
                rc2.resize_with(batch_n, Vec::new);
            }
            // Compute RC and pack flat arrays
            let total_mates = if is_pe { batch_n * 2 } else { batch_n };
            let total_bases: usize = batch1[..batch_n].iter().map(|r| r.seq_enc.len()).sum::<usize>()
                + if is_pe {
                    batch2[..batch_n].iter().map(|r| r.seq_enc.len()).sum::<usize>()
                } else {
                    0
                };
            let mut flat_fwd = Vec::with_capacity(total_bases);
            let mut flat_rc = Vec::with_capacity(total_bases);
            let mut offsets = Vec::with_capacity(total_mates);
            let mut lens = Vec::with_capacity(total_mates);

            for i in 0..batch_n {
                simd::revcomp_enc_into(&batch1[i].seq_enc, &mut rc1[i]);
                offsets.push(flat_fwd.len() as u32);
                lens.push(batch1[i].seq_enc.len() as u16);
                flat_fwd.extend_from_slice(&batch1[i].seq_enc);
                flat_rc.extend_from_slice(&rc1[i]);
            }
            mate2_seed_offset = batch_n;
            if is_pe {
                for i in 0..batch_n {
                    simd::revcomp_enc_into(&batch2[i].seq_enc, &mut rc2[i]);
                    offsets.push(flat_fwd.len() as u32);
                    lens.push(batch2[i].seq_enc.len() as u16);
                    flat_fwd.extend_from_slice(&batch2[i].seq_enc);
                    flat_rc.extend_from_slice(&rc2[i]);
                }
            }

            gpu.seed_batch(
                &flat_fwd,
                &flat_rc,
                &offsets,
                &lens,
                cfg.seed_split_min,
                cfg.seed_multimap_nmax,
                cfg.seed_search_start_lmax,
                MAX_SEEDS_PER_READ as u32,
                &mut gpu_seeds_buf,
                &mut gpu_counts_buf,
            )?;
            gpu_seeds_ready = true;
        }

        // Parallel chunked alignment + SAM formatting (maintaining 100% deterministic input order!)
        let use_sam_text_fastpath = matches!(sink, AlignSink::SamUnsorted(_));
        let sub_chunks = (n_threads * 4).min(batch_n).max(1);
        let sub_size = batch_n.div_ceil(sub_chunks);

        for cid in 0..sub_chunks {
            chunk_sam_texts[cid].clear();
            chunk_records[cid].clear();
            chunk_unm1[cid].clear();
            chunk_unm2[cid].clear();
        }

        let next_chunk = AtomicUsize::new(0);
        let b1_ref = &batch1[..batch_n];
        let b2_ref = if is_pe { &batch2[..batch_n] } else { &batch2[..0] };
        let rc1_ref = &rc1;
        let rc2_ref = &rc2;
        let gseeds_ref = &gpu_seeds_buf;
        let gcounts_ref = &gpu_counts_buf;

        // Safe disjoint mutable access to chunk output slots & per-worker accumulators via raw pointers
        let sam_ptr = chunk_sam_texts.as_mut_ptr() as usize;
        let rec_ptr = chunk_records.as_mut_ptr() as usize;
        let wacc_ptr = worker_accums.as_mut_ptr() as usize;
        let wscr_ptr = worker_scratches.as_mut_ptr() as usize;
        let u1_ptr = chunk_unm1.as_mut_ptr() as usize;
        let u2_ptr = chunk_unm2.as_mut_ptr() as usize;

        std::thread::scope(|s| {
            let nc_ref = &next_chunk;
            for tid in 0..n_threads.min(sub_chunks) {
                s.spawn(move || {
                    let mut local_rc1 = Vec::with_capacity(256);
                    let mut local_rc2 = Vec::with_capacity(256);
                    let mut local_seeds1 = Vec::with_capacity(MAX_SEEDS_PER_READ);
                    let mut local_seeds2 = Vec::with_capacity(MAX_SEEDS_PER_READ);
                    let mut local_recs = Vec::with_capacity(16);
                    let acc = unsafe { &mut *(wacc_ptr as *mut ChunkAccum).add(tid) };
                    let scratch = unsafe { &mut *(wscr_ptr as *mut AlignScratch).add(tid) };

                    loop {
                        let cid = nc_ref.fetch_add(1, Ordering::Relaxed);
                        if cid >= sub_chunks {
                            break;
                        }
                        let lo = cid * sub_size;
                        let hi = (lo + sub_size).min(batch_n);
                        if lo >= hi {
                            continue;
                        }
                        let sam_out = unsafe { &mut *(sam_ptr as *mut String).add(cid) };
                        let rec_out = unsafe { &mut *(rec_ptr as *mut Vec<AlignRecord>).add(cid) };
                        let u1_out = unsafe { &mut *(u1_ptr as *mut String).add(cid) };
                        let u2_out = unsafe { &mut *(u2_ptr as *mut String).add(cid) };

                        if emit_output && use_sam_text_fastpath {
                            let need = (hi - lo) * 260;
                            if sam_out.capacity() < need {
                                sam_out.reserve(need - sam_out.len());
                            }
                        }

                        for i in lo..hi {
                            let rec1 = &b1_ref[i];
                            let q1_rc_slice: &[u8] = if gpu_seeds_ready {
                                &rc1_ref[i]
                            } else {
                                simd::revcomp_enc_into(&rec1.seq_enc, &mut local_rc1);
                                &local_rc1
                            };

                            let seeds1: &[CudaSeed] = if gpu_seeds_ready {
                                let cnt = gcounts_ref[i] as usize;
                                let off = i * MAX_SEEDS_PER_READ;
                                &gseeds_ref[off..off + cnt]
                            } else {
                                idx.collect_mmp_seeds(
                                    &rec1.seq_enc,
                                    q1_rc_slice,
                                    cfg.seed_split_min,
                                    cfg.seed_multimap_nmax,
                                    cfg.seed_search_start_lmax,
                                    MAX_SEEDS_PER_READ,
                                    &mut local_seeds1,
                                );
                                &local_seeds1
                            };

                            let (res, total_len): (ReadResult, u64) = if is_pe {
                                let rec2 = &b2_ref[i];
                                let q2_rc_slice: &[u8] = if gpu_seeds_ready {
                                    &rc2_ref[i]
                                } else {
                                    simd::revcomp_enc_into(&rec2.seq_enc, &mut local_rc2);
                                    &local_rc2
                                };
                                let seeds2: &[CudaSeed] = if gpu_seeds_ready {
                                    let idx2 = mate2_seed_offset + i;
                                    let cnt = gcounts_ref[idx2] as usize;
                                    let off = idx2 * MAX_SEEDS_PER_READ;
                                    &gseeds_ref[off..off + cnt]
                                } else {
                                    idx.collect_mmp_seeds(
                                        &rec2.seq_enc,
                                        q2_rc_slice,
                                        cfg.seed_split_min,
                                        cfg.seed_multimap_nmax,
                                        cfg.seed_search_start_lmax,
                                        MAX_SEEDS_PER_READ,
                                        &mut local_seeds2,
                                    );
                                    &local_seeds2
                                };
                                let r = align::align_pe_from_seeds_with_scratch(
                                    idx,
                                    cfg,
                                    &rec1.seq_enc,
                                    q1_rc_slice,
                                    seeds1,
                                    &rec2.seq_enc,
                                    q2_rc_slice,
                                    seeds2,
                                    scratch,
                                );
                                (r, (rec1.seq_enc.len() + rec2.seq_enc.len()) as u64)
                            } else {
                                let r = align::align_se_from_seeds_with_scratch(
                                    idx,
                                    cfg,
                                    &rec1.seq_enc,
                                    q1_rc_slice,
                                    seeds1,
                                    scratch,
                                );
                                (r, rec1.seq_enc.len() as u64)
                            };

                            acc.record_read(idx, cfg, total_len, &res);

                            if emit_output {
                                if res.hits.is_empty() && cfg.out_reads_unmapped_fastx {
                                    write_fastx_str(u1_out, rec1);
                                    if is_pe {
                                        write_fastx_str(u2_out, &b2_ref[i]);
                                    }
                                }
                                if cfg.out_sam_format != SamFormat::None {
                                    if use_sam_text_fastpath {
                                        if is_pe {
                                            let rec2 = &b2_ref[i];
                                            let q2_rc_slice: &[u8] = if gpu_seeds_ready {
                                                &rc2_ref[i]
                                            } else {
                                                &local_rc2
                                            };
                                            format_sam_pe_direct(
                                                idx,
                                                cfg,
                                                rec1,
                                                q1_rc_slice,
                                                rec2,
                                                q2_rc_slice,
                                                &res.hits,
                                                sam_out,
                                            );
                                        } else {
                                            format_sam_se_direct(
                                                idx,
                                                cfg,
                                                rec1,
                                                q1_rc_slice,
                                                &res.hits,
                                                sam_out,
                                            );
                                        }
                                    } else {
                                        local_recs.clear();
                                        let order = base_order + i as u64;
                                        if is_pe {
                                            let rec2 = &b2_ref[i];
                                            let q2_rc_slice: &[u8] = if gpu_seeds_ready {
                                                &rc2_ref[i]
                                            } else {
                                                &local_rc2
                                            };
                                            build_records_for_pe(
                                                idx,
                                                cfg,
                                                order,
                                                rec1,
                                                q1_rc_slice,
                                                rec2,
                                                q2_rc_slice,
                                                &res.hits,
                                                &mut local_recs,
                                            );
                                        } else {
                                            build_records_for_se(
                                                idx,
                                                cfg,
                                                order,
                                                rec1,
                                                q1_rc_slice,
                                                &res.hits,
                                                &mut local_recs,
                                            );
                                        }
                                        rec_out.append(&mut local_recs);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });

        // Emit outputs in exact deterministic chunk order 0..sub_chunks
        for cid in 0..sub_chunks {
            if emit_output {
                if use_sam_text_fastpath {
                    sink.write_sam_text(&chunk_sam_texts[cid])?;
                } else if !chunk_records[cid].is_empty() {
                    let recs = std::mem::take(&mut chunk_records[cid]);
                    sink.push_records(idx, cfg, recs)?;
                }
                if let Some(ref mut w1) = unm1_w {
                    if !chunk_unm1[cid].is_empty() {
                        w1.write_all(chunk_unm1[cid].as_bytes())
                            .map_err(|e| format!("unmapped mate1 write error: {e}"))?;
                    }
                }
                if let Some(ref mut w2) = unm2_w {
                    if !chunk_unm2[cid].is_empty() {
                        w2.write_all(chunk_unm2[cid].as_bytes())
                            .map_err(|e| format!("unmapped mate2 write error: {e}"))?;
                    }
                }
            }
        }
    }

    for wa in worker_accums {
        total_accum.merge(wa);
    }

    if emit_output {
        sink.finish(idx, cfg)?;
        if let Some(mut w1) = unm1_w {
            w1.flush().map_err(|e| format!("flush error: {e}"))?;
        }
        if let Some(mut w2) = unm2_w {
            w2.flush().map_err(|e| format!("flush error: {e}"))?;
        }
    }

    Ok((total_accum, ()))
}

fn write_fastx_str(dst: &mut String, rec: &ReadRecord) {
    let seq = std::str::from_utf8(&rec.seq_ascii).unwrap_or("");
    if rec.qual.is_empty() {
        dst.push('>');
        dst.push_str(&rec.name);
        dst.push('\n');
        dst.push_str(seq);
        dst.push('\n');
    } else {
        let qual = std::str::from_utf8(&rec.qual).unwrap_or("");
        dst.push('@');
        dst.push_str(&rec.name);
        dst.push('\n');
        dst.push_str(seq);
        dst.push_str("\n+\n");
        dst.push_str(qual);
        dst.push('\n');
    }
}
