//! minimap2-fast: Clean-room pure-Rust + C11 AVX-512/AVX2 SIMD + Dual CUDA 13/12
//! minimizer-based sequence alignment engine compatible with minimap2.

pub mod align;
pub mod chain;
pub mod cli;
pub mod fastx;
pub mod format;
pub mod gpu;
pub mod index;
pub mod inflate;
pub mod simd;
pub mod sketch;
pub mod util;

use align::{align_chains_batch_flat, align_chains_for_read_cpu, chains_to_unaligned_hits, AlignedHit, CpuAlignScratch};
use chain::{
    collect_anchors_for_query_buf, extract_and_classify_chains_buf,
    extract_and_classify_chains_slice, select_best_sr_pair, Chain, ChainExtractScratch,
    QueryAnchors,
};
#[cfg(test)]
use chain::{extract_and_classify_chains, run_chain_dp_batch};
use cli::{Config, VERSION_STR};
use fastx::{read_fastx_store, FastxStore, NT4_TABLE};
use format::{
    extract_rg_id, format_paf_read, format_sam_pe, format_sam_se, write_sam_header, SamScratch,
};
use gpu::GpuBackend;
use index::MinimizerIndex;
use simd::{cpu_isa_name, Mm2ChainParams};
use sketch::Minimizer;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use util::{effective_threads, par_for, par_map};

pub fn print_info(cfg: &Config) {
    println!("minimap2-fast {}", VERSION_STR);
    println!("cpu_isa={}", cpu_isa_name());
    match GpuBackend::try_init(cli::DeviceMode::Auto, cfg.gpu_id) {
        Ok(Some(gb)) => {
            println!(
                "gpu=available name=\"{}\" flavor={} cc={}.{} sms={} driver={} runtime={} mem_mib={} lib={}",
                gb.info.name,
                gb.info.flavor,
                gb.info.cc_major,
                gb.info.cc_minor,
                gb.info.sms,
                gb.info.driver_ver,
                gb.info.runtime_ver,
                gb.info.total_mem / (1024 * 1024),
                gb.info.lib_path.display()
            );
        }
        Ok(None) => println!("gpu=unavailable (CPU fallback active)"),
        Err(e) => println!("gpu=error ({})", e),
    }
}

pub fn run_pipeline(cfg: &Config) -> Result<(), String> {
    let t0 = Instant::now();
    let n_threads = effective_threads(cfg.threads);

    if !cfg.target.exists() && cfg.target.to_str() != Some("-") {
        return Err(format!(
            "[ERROR] target file '{}' does not exist",
            cfg.target.display()
        ));
    }

    let idx = if MinimizerIndex::is_mmi_file(&cfg.target) {
        MinimizerIndex::load_mmi(&cfg.target)?
    } else {
        let ref_store = read_fastx_store(&cfg.target)?;
        if ref_store.is_empty() {
            return Err(format!(
                "[ERROR] target '{}' contains no sequences",
                cfg.target.display()
            ));
        }
        MinimizerIndex::build_from_store(
            &ref_store,
            cfg.k,
            cfg.w,
            cfg.hpc,
            cfg.occ_frac,
            cfg.max_occ_override,
            n_threads,
        )
    };

    let t_idx = t0.elapsed().as_secs_f64();
    eprintln!(
        "[M::minimap2-fast] indexed {} contigs ({} bp, k={}, w={}, hpc={}, occ_max={}) in {:.3}s (isa={})",
        idx.contigs.len(),
        idx.ref_seq.len(),
        idx.k,
        idx.w,
        idx.hpc,
        idx.occ_max,
        t_idx,
        cpu_isa_name()
    );

    if let Some(ref dump_path) = cfg.dump_index {
        idx.save_mmi(dump_path)?;
        eprintln!(
            "[M::minimap2-fast] dumped index to '{}'",
            dump_path.display()
        );
    }

    if cfg.queries.is_empty() {
        return Ok(());
    }

    for qp in &cfg.queries {
        if qp.to_str() != Some("-") && !qp.exists() {
            return Err(format!(
                "[ERROR] query file '{}' does not exist",
                qp.display()
            ));
        }
    }

    let gpu = GpuBackend::try_init(cfg.device, cfg.gpu_id)?;
    let mut gpu_idx_uploaded = false;
    if let Some(ref gb) = gpu {
        eprintln!(
            "[M::minimap2-fast] GPU active: {} ({}, cc={}.{}, SMs={}, lib={})",
            gb.info.name,
            gb.info.flavor,
            gb.info.cc_major,
            gb.info.cc_minor,
            gb.info.sms,
            gb.info.lib_path.display()
        );
        if !idx.hpc
            && idx.w <= 32
            && gb
                .upload_index(
                    &idx.ht_keys,
                    &idx.ht_vals,
                    &idx.positions,
                    idx.k as i32,
                    idx.w as i32,
                )
                .is_ok()
        {
            gpu_idx_uploaded = true;
        }
    } else {
        eprintln!(
            "[M::minimap2-fast] CPU backend active (isa={}, threads={})",
            cpu_isa_name(),
            n_threads
        );
    }

    let mut out_writer: Box<dyn Write> = if let Some(ref out_path) = cfg.out_file {
        let f = File::create(out_path)
            .map_err(|e| format!("[ERROR] cannot create output '{}': {e}", out_path.display()))?;
        Box::new(BufWriter::with_capacity(1 << 20, f))
    } else {
        Box::new(BufWriter::with_capacity(1 << 20, io::stdout().lock()))
    };

    if cfg.out_sam {
        let mut hdr = String::new();
        write_sam_header(&mut hdr, &idx, cfg);
        out_writer
            .write_all(hdr.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
    }

    let need_align = cfg.out_sam || cfg.out_cigar || cfg.cs_mode != cli::CsMode::None;
    let batch_bp_cap = if gpu.is_some() {
        cfg.minibatch_bases.clamp(2_000_000, 40_000_000) as usize
    } else {
        cfg.minibatch_bases.clamp(2_000_000, 8_000_000) as usize
    };

    if cfg.sr_mode && cfg.queries.len() == 2 {
        let (r1_res, r2_res) = std::thread::scope(|s| {
            let h1 = s.spawn(|| read_fastx_store(&cfg.queries[0]));
            let h2 = s.spawn(|| read_fastx_store(&cfg.queries[1]));
            (h1.join().unwrap(), h2.join().unwrap())
        });
        let r1 = r1_res?;
        let r2 = r2_res?;
        if r1.len() != r2.len() {
            return Err(format!(
                "[ERROR] paired-end read count mismatch: '{}' has {} reads vs '{}' has {} reads",
                cfg.queries[0].display(),
                r1.len(),
                cfg.queries[1].display(),
                r2.len()
            ));
        }
        process_paired_end(
            &idx,
            &r1,
            &r2,
            cfg,
            gpu.as_ref(),
            gpu_idx_uploaded,
            n_threads,
            need_align,
            batch_bp_cap,
            &mut out_writer,
        )?;
    } else {
        for qp in &cfg.queries {
            let reads = read_fastx_store(qp)?;
            process_single_end(
                &idx,
                &reads,
                cfg,
                gpu.as_ref(),
                gpu_idx_uploaded,
                n_threads,
                need_align,
                batch_bp_cap,
                &mut out_writer,
            )?;
        }
    }

    out_writer
        .flush()
        .map_err(|e| format!("output flush error: {e}"))?;
    eprintln!(
        "[M::minimap2-fast] finished in {:.3}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Flat-encode a batch of reads into a single contiguous NT4 buffer (zero per-read Vec allocs!).
fn flat_encode_batch<'a, F>(b_len: usize, n_threads: usize, get_seq: F) -> (Vec<u8>, Vec<u32>)
where
    F: Fn(usize) -> &'a [u8] + Sync,
{
    let mut offs = Vec::with_capacity(b_len + 1);
    let mut total = 0usize;
    offs.push(0u32);
    for i in 0..b_len {
        total += get_seq(i).len();
        offs.push(total as u32);
    }
    let mut flat = vec![0u8; total];
    let flat_ptr = flat.as_mut_ptr() as usize;
    par_for(b_len, 128, n_threads, |i| {
        let src = get_seq(i);
        let dst = unsafe {
            std::slice::from_raw_parts_mut((flat_ptr as *mut u8).add(offs[i] as usize), src.len())
        };
        let tbl = &NT4_TABLE;
        for (d, &b) in dst.iter_mut().zip(src.iter()) {
            *d = tbl[b as usize];
        }
    });
    (flat, offs)
}

/// Produce chains for a flat-encoded batch using either full GPU-resident seeding+chaining
/// or parallel CPU-SIMD seeding+chaining (100% BIT-EXACT!).
fn seed_and_chain_to_chains(
    idx: &MinimizerIndex,
    q_nt4_flat: &[u8],
    q_offs: &[u32],
    cfg: &Config,
    gpu: Option<&GpuBackend>,
    gpu_idx_uploaded: bool,
    n_threads: usize,
) -> Result<Vec<Vec<Chain>>, String> {
    let b_len = q_offs.len().saturating_sub(1);
    let idx_k = idx.k as i32;

    if let Some(gb) = gpu {
        if gpu_idx_uploaded && b_len >= 32 {
            let params = Mm2ChainParams {
                max_dist_x: cfg.max_gap_ref,
                max_dist_y: cfg.max_gap,
                bw: cfg.bw,
                max_iter: cfg.max_chain_iter,
                avg_span_num: idx_k,
            };
            let (anc_offs, dedup_lens, rr, ax, ay, aw, out_f, out_p) =
                gb.seed_and_chain_batch(q_nt4_flat, q_offs, &params)?;

            let read_ids: Vec<usize> = (0..b_len).collect();
            let chains_batch: Vec<Vec<Chain>> = par_map(&read_ids, 64, n_threads, |_, &i| {
                let s = anc_offs[i] as usize;
                let len = dedup_lens[i] as usize;
                if len == 0 {
                    return Vec::new();
                }
                let e = s + len;
                let qlen = (q_offs[i + 1] - q_offs[i]) as i32;
                extract_and_classify_chains_slice(
                    &rr[s..e],
                    &ax[s..e],
                    &ay[s..e],
                    &aw[s..e],
                    &out_f[s..e],
                    &out_p[s..e],
                    qlen,
                    cfg,
                    idx_k,
                )
            });
            return Ok(chains_batch);
        }
    }

    // Zero-churn CPU path: each worker fuses sketch -> seed -> sort -> chain DP -> extract
    // using thread-local reusable buffers (eliminates ~900k per-read Vec allocs on SR PE!).
    if gpu.is_none() {
        let params = Mm2ChainParams {
            max_dist_x: cfg.max_gap_ref,
            max_dist_y: cfg.max_gap,
            bw: cfg.bw,
            max_iter: cfg.max_chain_iter,
            avg_span_num: idx_k,
        };
        let mut chains_batch: Vec<Vec<Chain>> = (0..b_len).map(|_| Vec::new()).collect();
        let ch_ptr = chains_batch.as_mut_ptr() as usize;
        let t = n_threads.max(1).min(b_len.max(1));
        let next = AtomicUsize::new(0);
        let chunk = 64usize;

        std::thread::scope(|s| {
            for _ in 0..t {
                let next_ref = &next;
                s.spawn(move || {
                    let mut mins: Vec<Minimizer> = Vec::with_capacity(256);
                    let mut raw: Vec<(u64, i32, i32, i32)> = Vec::with_capacity(512);
                    let mut qa = QueryAnchors::default();
                    let mut f: Vec<i32> = Vec::with_capacity(256);
                    let mut p: Vec<i32> = Vec::with_capacity(256);
                    let mut ex_scratch = ChainExtractScratch::default();
                    loop {
                        let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                        if start >= b_len {
                            break;
                        }
                        let end = (start + chunk).min(b_len);
                        for i in start..end {
                            let nt4 = &q_nt4_flat[q_offs[i] as usize..q_offs[i + 1] as usize];
                            collect_anchors_for_query_buf(idx, nt4, &mut mins, &mut raw, &mut qa);
                            let n = qa.x.len();
                            if n == 0 {
                                continue;
                            }
                            if f.len() < n {
                                f.resize(n, 0);
                                p.resize(n, -1);
                            }
                            simd::chain_dp_dispatched(
                                &qa.rid_rev,
                                &qa.x,
                                &qa.y,
                                &qa.w,
                                &params,
                                &mut f[..n],
                                &mut p[..n],
                            );
                            let chains = extract_and_classify_chains_buf(
                                &qa.rid_rev,
                                &qa.x,
                                &qa.y,
                                &qa.w,
                                &f[..n],
                                &p[..n],
                                nt4.len() as i32,
                                cfg,
                                idx_k,
                                &mut ex_scratch,
                            );
                            if !chains.is_empty() {
                                unsafe {
                                    *(ch_ptr as *mut Vec<Chain>).add(i) = chains;
                                }
                            }
                        }
                    }
                });
            }
        });
        return Ok(chains_batch);
    }

    // HPC map-pb (or small batch) with GPU chaining DP
    let mut q_anc: Vec<QueryAnchors> = (0..b_len).map(|_| QueryAnchors::default()).collect();
    let anc_ptr = q_anc.as_mut_ptr() as usize;
    let t = n_threads.max(1).min(b_len.max(1));
    let next = AtomicUsize::new(0);
    let chunk = 64usize;

    std::thread::scope(|s| {
        for _ in 0..t {
            let next_ref = &next;
            s.spawn(move || {
                let mut mins: Vec<Minimizer> = Vec::with_capacity(256);
                let mut raw: Vec<(u64, i32, i32, i32)> = Vec::with_capacity(512);
                loop {
                    let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if start >= b_len {
                        break;
                    }
                    let end = (start + chunk).min(b_len);
                    for i in start..end {
                        let nt4 = &q_nt4_flat[q_offs[i] as usize..q_offs[i + 1] as usize];
                        let mut qa = QueryAnchors::default();
                        collect_anchors_for_query_buf(idx, nt4, &mut mins, &mut raw, &mut qa);
                        unsafe {
                            *(anc_ptr as *mut QueryAnchors).add(i) = qa;
                        }
                    }
                }
            });
        }
    });

    let (all_f, all_p) = chain::run_chain_dp_batch(&q_anc, cfg, idx_k, gpu, n_threads)?;
    let chains_batch: Vec<Vec<Chain>> = par_map(&q_anc, 64, n_threads, |i, qa| {
        let qlen = (q_offs[i + 1] - q_offs[i]) as i32;
        chain::extract_and_classify_chains(qa, &all_f[i], &all_p[i], qlen, cfg, idx_k)
    });
    Ok(chains_batch)
}

#[allow(clippy::too_many_arguments)]
fn process_single_end(
    idx: &MinimizerIndex,
    reads: &FastxStore,
    cfg: &Config,
    gpu: Option<&GpuBackend>,
    gpu_idx_uploaded: bool,
    n_threads: usize,
    need_align: bool,
    batch_bp_cap: usize,
    out_writer: &mut Box<dyn Write>,
) -> Result<(), String> {
    let rg_id = extract_rg_id(&cfg.read_group);
    if gpu.is_none() {
        let total_reads = reads.len();
        if total_reads == 0 {
            return Ok(());
        }
        let idx_k = idx.k as i32;
        let params = Mm2ChainParams {
            max_dist_x: cfg.max_gap_ref,
            max_dist_y: cfg.max_gap,
            bw: cfg.bw,
            max_iter: cfg.max_chain_iter,
            avg_span_num: idx_k,
        };
        const FMT_CHUNK: usize = 64;
        const WINDOW_READS: usize = 8192;
        let mut w_start = 0usize;
        while w_start < total_reads {
            let w_end = (w_start + WINDOW_READS).min(total_reads);
            let w_len = w_end - w_start;
            let n_chunks = w_len.div_ceil(FMT_CHUNK);
            let mut formatted: Vec<String> = (0..n_chunks).map(|_| String::new()).collect();
            let fmt_ptr = formatted.as_mut_ptr() as usize;
            let next = AtomicUsize::new(0);
            let t = n_threads.max(1).min(n_chunks);

            let run_chunk = |ci: usize,
                             nt4_buf: &mut Vec<u8>,
                             mins: &mut Vec<Minimizer>,
                             raw: &mut Vec<(u64, i32, i32, i32)>,
                             qa: &mut QueryAnchors,
                             f: &mut Vec<i32>,
                             p: &mut Vec<i32>,
                             ex_scratch: &mut ChainExtractScratch,
                             align_ws: &mut CpuAlignScratch,
                             out_hits: &mut Vec<AlignedHit>,
                             sam_scratch: &mut SamScratch| {
                let lo = w_start + ci * FMT_CHUNK;
                let hi = (lo + FMT_CHUNK).min(w_end);
                let mut s = String::with_capacity((hi - lo) * 256);
                for rec_idx in lo..hi {
                    let seq = reads.seq(rec_idx);
                    nt4_buf.clear();
                    nt4_buf.reserve(seq.len());
                    let tbl = &NT4_TABLE;
                    for &b in seq {
                        nt4_buf.push(tbl[b as usize]);
                    }
                    collect_anchors_for_query_buf(idx, nt4_buf, mins, raw, qa);
                    let n = qa.x.len();
                    let chains = if n == 0 {
                        Vec::new()
                    } else {
                        if f.len() < n {
                            f.resize(n, 0);
                            p.resize(n, -1);
                        }
                        simd::chain_dp_dispatched(
                            &qa.rid_rev,
                            &qa.x,
                            &qa.y,
                            &qa.w,
                            &params,
                            &mut f[..n],
                            &mut p[..n],
                        );
                        extract_and_classify_chains_buf(
                            &qa.rid_rev,
                            &qa.x,
                            &qa.y,
                            &qa.w,
                            &f[..n],
                            &p[..n],
                            nt4_buf.len() as i32,
                            cfg,
                            idx_k,
                            ex_scratch,
                        )
                    };
                    if need_align {
                        align_chains_for_read_cpu(idx, nt4_buf, &chains, cfg, align_ws, out_hits);
                    } else {
                        out_hits.clear();
                        out_hits.extend(chains_to_unaligned_hits(&chains));
                    }
                    if cfg.out_sam {
                        format_sam_se(
                            &mut s,
                            reads,
                            rec_idx,
                            out_hits,
                            idx,
                            cfg,
                            rg_id,
                            sam_scratch,
                        );
                    } else {
                        format_paf_read(&mut s, reads.name(rec_idx), seq.len(), out_hits, idx);
                    }
                }
                if !s.is_empty() {
                    unsafe {
                        std::ptr::swap((fmt_ptr as *mut String).add(ci), &mut s);
                    }
                }
            };

            if t == 1 {
                let mut nt4_buf = Vec::new();
                let mut mins = Vec::with_capacity(256);
                let mut raw = Vec::with_capacity(512);
                let mut qa = QueryAnchors::default();
                let mut f = Vec::with_capacity(256);
                let mut p = Vec::with_capacity(256);
                let mut ex_scratch = ChainExtractScratch::default();
                let mut align_ws = CpuAlignScratch::default();
                let mut out_hits = Vec::new();
                let mut sam_scratch = SamScratch::default();
                for ci in 0..n_chunks {
                    run_chunk(
                        ci,
                        &mut nt4_buf,
                        &mut mins,
                        &mut raw,
                        &mut qa,
                        &mut f,
                        &mut p,
                        &mut ex_scratch,
                        &mut align_ws,
                        &mut out_hits,
                        &mut sam_scratch,
                    );
                }
            } else {
                std::thread::scope(|sc| {
                    for _ in 0..t {
                        let next_ref = &next;
                        sc.spawn(move || {
                            let mut nt4_buf = Vec::new();
                            let mut mins = Vec::with_capacity(256);
                            let mut raw = Vec::with_capacity(512);
                            let mut qa = QueryAnchors::default();
                            let mut f = Vec::with_capacity(256);
                            let mut p = Vec::with_capacity(256);
                            let mut ex_scratch = ChainExtractScratch::default();
                            let mut align_ws = CpuAlignScratch::default();
                            let mut out_hits = Vec::new();
                            let mut sam_scratch = SamScratch::default();
                            loop {
                                let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                                if ci >= n_chunks {
                                    break;
                                }
                                run_chunk(
                                    ci,
                                    &mut nt4_buf,
                                    &mut mins,
                                    &mut raw,
                                    &mut qa,
                                    &mut f,
                                    &mut p,
                                    &mut ex_scratch,
                                    &mut align_ws,
                                    &mut out_hits,
                                    &mut sam_scratch,
                                );
                            }
                        });
                    }
                });
            }

            for s in &formatted {
                if !s.is_empty() {
                    out_writer
                        .write_all(s.as_bytes())
                        .map_err(|e| format!("write error: {e}"))?;
                }
            }
            w_start = w_end;
        }
        return Ok(());
    }

    let mut start = 0usize;
    while start < reads.len() {
        let mut end = start;
        let mut bp = 0usize;
        while end < reads.len() && (end == start || bp < batch_bp_cap) {
            bp += reads.seq(end).len().max(1);
            end += 1;
            if end - start >= 100_000 {
                break;
            }
        }
        let b_len = end - start;

        let (q_nt4_flat, q_offs) =
            flat_encode_batch(b_len, n_threads, |i| reads.seq(start + i));

        let chains_batch = seed_and_chain_to_chains(
            idx,
            &q_nt4_flat,
            &q_offs,
            cfg,
            gpu,
            gpu_idx_uploaded,
            n_threads,
        )?;

        let hits_batch: Vec<Vec<AlignedHit>> = if need_align {
            align_chains_batch_flat(idx, &q_nt4_flat, &q_offs, &chains_batch, cfg, gpu, n_threads)?
        } else {
            par_map(&chains_batch, 64, n_threads, |_, cs| {
                chains_to_unaligned_hits(cs)
            })
        };

        // Chunked parallel formatting (256 reads per output buffer)
        const FMT_CHUNK: usize = 256;
        let n_chunks = b_len.div_ceil(FMT_CHUNK);
        let chunk_ids: Vec<usize> = (0..n_chunks).collect();
        let formatted: Vec<String> = par_map(&chunk_ids, 1, n_threads, |_, &ci| {
            let lo = ci * FMT_CHUNK;
            let hi = (lo + FMT_CHUNK).min(b_len);
            let mut s = String::with_capacity((hi - lo) * 256);
            let mut scratch = SamScratch::default();
            for (i, hits) in hits_batch.iter().enumerate().take(hi).skip(lo) {
                let rec_idx = start + i;
                if cfg.out_sam {
                    format_sam_se(&mut s, reads, rec_idx, hits, idx, cfg, rg_id, &mut scratch);
                } else {
                    format_paf_read(&mut s, reads.name(rec_idx), reads.seq(rec_idx).len(), hits, idx);
                }
            }
            s
        });

        for s in &formatted {
            if !s.is_empty() {
                out_writer
                    .write_all(s.as_bytes())
                    .map_err(|e| format!("write error: {e}"))?;
            }
        }

        start = end;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn process_paired_end(
    idx: &MinimizerIndex,
    r1: &FastxStore,
    r2: &FastxStore,
    cfg: &Config,
    gpu: Option<&GpuBackend>,
    gpu_idx_uploaded: bool,
    n_threads: usize,
    need_align: bool,
    batch_bp_cap: usize,
    out_writer: &mut Box<dyn Write>,
) -> Result<(), String> {
    let rg_id = extract_rg_id(&cfg.read_group);
    let n_pairs = r1.len();
    if gpu.is_none() {
        if n_pairs == 0 {
            return Ok(());
        }
        let idx_k = idx.k as i32;
        let params = Mm2ChainParams {
            max_dist_x: cfg.max_gap_ref,
            max_dist_y: cfg.max_gap,
            bw: cfg.bw,
            max_iter: cfg.max_chain_iter,
            avg_span_num: idx_k,
        };
        const FMT_CHUNK: usize = 256;
        const WINDOW_PAIRS: usize = 16_384;
        let run_one = |seq: &[u8],
                       nt4_buf: &mut Vec<u8>,
                       mins: &mut Vec<Minimizer>,
                       raw: &mut Vec<(u64, i32, i32, i32)>,
                       qa: &mut QueryAnchors,
                       f: &mut Vec<i32>,
                       p: &mut Vec<i32>,
                       ex_scratch: &mut ChainExtractScratch|
         -> Vec<Chain> {
            nt4_buf.clear();
            nt4_buf.reserve(seq.len());
            let tbl = &NT4_TABLE;
            for &b in seq {
                nt4_buf.push(tbl[b as usize]);
            }
            collect_anchors_for_query_buf(idx, nt4_buf, mins, raw, qa);
            let n = qa.x.len();
            if n == 0 {
                return Vec::new();
            }
            if f.len() < n {
                f.resize(n, 0);
                p.resize(n, -1);
            }
            simd::chain_dp_dispatched(
                &qa.rid_rev,
                &qa.x,
                &qa.y,
                &qa.w,
                &params,
                &mut f[..n],
                &mut p[..n],
            );
            extract_and_classify_chains_buf(
                &qa.rid_rev,
                &qa.x,
                &qa.y,
                &qa.w,
                &f[..n],
                &p[..n],
                nt4_buf.len() as i32,
                cfg,
                idx_k,
                ex_scratch,
            )
        };

        let mut w_start = 0usize;
        while w_start < n_pairs {
            let w_end = (w_start + WINDOW_PAIRS).min(n_pairs);
            let w_len = w_end - w_start;
            let n_chunks = w_len.div_ceil(FMT_CHUNK);
            let mut formatted: Vec<String> = (0..n_chunks).map(|_| String::new()).collect();
            let fmt_ptr = formatted.as_mut_ptr() as usize;
            let next = AtomicUsize::new(0);
            let t = n_threads.max(1).min(n_chunks);

            let run_chunk = |ci: usize,
                             nt4_1: &mut Vec<u8>,
                             nt4_2: &mut Vec<u8>,
                             mins: &mut Vec<Minimizer>,
                             raw: &mut Vec<(u64, i32, i32, i32)>,
                             qa: &mut QueryAnchors,
                             f: &mut Vec<i32>,
                             p: &mut Vec<i32>,
                             ex_scratch: &mut ChainExtractScratch,
                             align_ws: &mut CpuAlignScratch,
                             h1: &mut Vec<AlignedHit>,
                             h2: &mut Vec<AlignedHit>,
                             sam_scratch: &mut SamScratch| {
                let lo = w_start + ci * FMT_CHUNK;
                let hi = (lo + FMT_CHUNK).min(w_end);
                let mut s = String::with_capacity((hi - lo) * 600);
                for rec_idx in lo..hi {
                    let s1 = r1.seq(rec_idx);
                    let s2 = r2.seq(rec_idx);
                    let mut c1 = run_one(s1, nt4_1, mins, raw, qa, f, p, ex_scratch);
                    let mut c2 = run_one(s2, nt4_2, mins, raw, qa, f, p, ex_scratch);
                    let paired = select_best_sr_pair(&mut c1, &mut c2, cfg.max_frag_len).is_some();
                    if need_align {
                        align_chains_for_read_cpu(idx, nt4_1, &c1, cfg, align_ws, h1);
                        align_chains_for_read_cpu(idx, nt4_2, &c2, cfg, align_ws, h2);
                    } else {
                        h1.clear();
                        h1.extend(chains_to_unaligned_hits(&c1));
                        h2.clear();
                        h2.extend(chains_to_unaligned_hits(&c2));
                    }
                    if cfg.out_sam {
                        let aligned_frag = if paired {
                            let p1 = h1.iter().find(|h| h.is_primary && !h.is_supp);
                            let p2 = h2.iter().find(|h| h.is_primary && !h.is_supp);
                            match (p1, p2) {
                                (Some(a), Some(b)) if a.rid == b.rid && a.rev != b.rev => {
                                    let (fwd, rev_m) = if !a.rev { (a, b) } else { (b, a) };
                                    let frag = rev_m.t_end - fwd.t_start;
                                    if frag > 0 && frag <= cfg.max_frag_len {
                                        Some(frag)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        format_sam_pe(
                            &mut s,
                            r1,
                            r2,
                            rec_idx,
                            h1,
                            h2,
                            aligned_frag,
                            idx,
                            cfg,
                            rg_id,
                            sam_scratch,
                        );
                    } else {
                        format_paf_read(&mut s, r1.name(rec_idx), s1.len(), h1, idx);
                        format_paf_read(&mut s, r2.name(rec_idx), s2.len(), h2, idx);
                    }
                }
                if !s.is_empty() {
                    unsafe {
                        std::ptr::swap((fmt_ptr as *mut String).add(ci), &mut s);
                    }
                }
            };

            if t == 1 {
                let mut nt4_1 = Vec::new();
                let mut nt4_2 = Vec::new();
                let mut mins = Vec::with_capacity(256);
                let mut raw = Vec::with_capacity(512);
                let mut qa = QueryAnchors::default();
                let mut f = Vec::with_capacity(256);
                let mut p = Vec::with_capacity(256);
                let mut ex_scratch = ChainExtractScratch::default();
                let mut align_ws = CpuAlignScratch::default();
                let mut h1 = Vec::new();
                let mut h2 = Vec::new();
                let mut sam_scratch = SamScratch::default();
                for ci in 0..n_chunks {
                    run_chunk(
                        ci,
                        &mut nt4_1,
                        &mut nt4_2,
                        &mut mins,
                        &mut raw,
                        &mut qa,
                        &mut f,
                        &mut p,
                        &mut ex_scratch,
                        &mut align_ws,
                        &mut h1,
                        &mut h2,
                        &mut sam_scratch,
                    );
                }
            } else {
                std::thread::scope(|sc| {
                    for _ in 0..t {
                        let next_ref = &next;
                        sc.spawn(move || {
                            let mut nt4_1 = Vec::new();
                            let mut nt4_2 = Vec::new();
                            let mut mins = Vec::with_capacity(256);
                            let mut raw = Vec::with_capacity(512);
                            let mut qa = QueryAnchors::default();
                            let mut f = Vec::with_capacity(256);
                            let mut p = Vec::with_capacity(256);
                            let mut ex_scratch = ChainExtractScratch::default();
                            let mut align_ws = CpuAlignScratch::default();
                            let mut h1 = Vec::new();
                            let mut h2 = Vec::new();
                            let mut sam_scratch = SamScratch::default();
                            loop {
                                let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                                if ci >= n_chunks {
                                    break;
                                }
                                run_chunk(
                                    ci,
                                    &mut nt4_1,
                                    &mut nt4_2,
                                    &mut mins,
                                    &mut raw,
                                    &mut qa,
                                    &mut f,
                                    &mut p,
                                    &mut ex_scratch,
                                    &mut align_ws,
                                    &mut h1,
                                    &mut h2,
                                    &mut sam_scratch,
                                );
                            }
                        });
                    }
                });
            }

            for s in &formatted {
                if !s.is_empty() {
                    out_writer
                        .write_all(s.as_bytes())
                        .map_err(|e| format!("write error: {e}"))?;
                }
            }
            w_start = w_end;
        }
        return Ok(());
    }

    let mut start = 0usize;
    while start < n_pairs {
        let mut end = start;
        let mut bp = 0usize;
        while end < n_pairs && (end == start || bp < batch_bp_cap) {
            bp += r1.seq(end).len().max(1) + r2.seq(end).len().max(1);
            end += 1;
            if end - start >= 50_000 {
                break;
            }
        }
        let b_pairs = end - start;
        let b_reads = b_pairs * 2;

        let (q_nt4_flat, q_offs) = flat_encode_batch(b_reads, n_threads, |idx_r| {
            let p_idx = start + (idx_r >> 1);
            if (idx_r & 1) == 0 {
                r1.seq(p_idx)
            } else {
                r2.seq(p_idx)
            }
        });

        let mut chains_batch = seed_and_chain_to_chains(
            idx,
            &q_nt4_flat,
            &q_offs,
            cfg,
            gpu,
            gpu_idx_uploaded,
            n_threads,
        )?;

        let mut proper_frags: Vec<Option<i32>> = vec![None; b_pairs];
        let ch_ptr = chains_batch.as_mut_ptr() as usize;
        let pf_ptr = proper_frags.as_mut_ptr() as usize;

        par_for(b_pairs, 128, n_threads, |pi| unsafe {
            let c1 = &mut *(ch_ptr as *mut Vec<Chain>).add(2 * pi);
            let c2 = &mut *(ch_ptr as *mut Vec<Chain>).add(2 * pi + 1);
            if let Some((_, _, frag)) = select_best_sr_pair(c1, c2, cfg.max_frag_len) {
                *(pf_ptr as *mut Option<i32>).add(pi) = Some(frag);
            }
        });

        let hits_batch: Vec<Vec<AlignedHit>> = if need_align {
            align_chains_batch_flat(idx, &q_nt4_flat, &q_offs, &chains_batch, cfg, gpu, n_threads)?
        } else {
            par_map(&chains_batch, 128, n_threads, |_, cs| {
                chains_to_unaligned_hits(cs)
            })
        };

        // Chunked parallel formatting (256 pairs per output buffer)
        const FMT_CHUNK: usize = 256;
        let n_chunks = b_pairs.div_ceil(FMT_CHUNK);
        let chunk_ids: Vec<usize> = (0..n_chunks).collect();
        let formatted: Vec<String> = par_map(&chunk_ids, 1, n_threads, |_, &ci| {
            let lo = ci * FMT_CHUNK;
            let hi = (lo + FMT_CHUNK).min(b_pairs);
            let mut s = String::with_capacity((hi - lo) * 600);
            let mut scratch = SamScratch::default();
            for pi in lo..hi {
                let rec_idx = start + pi;
                let h1 = &hits_batch[2 * pi];
                let h2 = &hits_batch[2 * pi + 1];
                if cfg.out_sam {
                    let aligned_frag = if proper_frags[pi].is_some() {
                        let p1 = h1.iter().find(|h| h.is_primary && !h.is_supp);
                        let p2 = h2.iter().find(|h| h.is_primary && !h.is_supp);
                        match (p1, p2) {
                            (Some(a), Some(b)) if a.rid == b.rid && a.rev != b.rev => {
                                let (fwd, rev_m) = if !a.rev { (a, b) } else { (b, a) };
                                let f = rev_m.t_end - fwd.t_start;
                                if f > 0 && f <= cfg.max_frag_len {
                                    Some(f)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    format_sam_pe(
                        &mut s,
                        r1,
                        r2,
                        rec_idx,
                        h1,
                        h2,
                        aligned_frag,
                        idx,
                        cfg,
                        rg_id,
                        &mut scratch,
                    );
                } else {
                    format_paf_read(&mut s, r1.name(rec_idx), r1.seq(rec_idx).len(), h1, idx);
                    format_paf_read(&mut s, r2.name(rec_idx), r2.seq(rec_idx).len(), h2, idx);
                }
            }
            s
        });

        for s in &formatted {
            if !s.is_empty() {
                out_writer
                    .write_all(s.as_bytes())
                    .map_err(|e| format!("write error: {e}"))?;
            }
        }

        start = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::align_chains_batch;
    use crate::chain::collect_anchors_for_query;
    use crate::fastx::{encode_seq_nt4, revcomp_ascii, SeqRecord};
    use crate::simd::{
        chain_dp_with_isa, cpu_isa_level, AlignScratch, Mm2AlignParams, Mm2ChainParams,
    };
    use crate::sketch::wang_hash64;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn base(&mut self) -> u8 {
            b"ACGT"[(self.next() >> 62) as usize]
        }
        fn seq(&mut self, len: usize) -> Vec<u8> {
            (0..len).map(|_| self.base()).collect()
        }
    }

    fn rescore_cigar(cigar: &[u32], q: &[u8], t: &[u8], p: &Mm2AlignParams) -> (i32, usize, usize) {
        let (mut qi, mut ti, mut sc) = (0usize, 0usize, 0i32);
        for &cop in cigar {
            let len = (cop >> 4) as usize;
            let op = cop & 0xF;
            match op {
                0 => {
                    for _ in 0..len {
                        let qa = q[qi];
                        let tb = t[ti];
                        qi += 1;
                        ti += 1;
                        sc += if qa >= 4 || tb >= 4 {
                            p.ambig
                        } else if qa == tb {
                            p.match_a
                        } else {
                            -p.mismatch_b
                        };
                    }
                }
                1 => {
                    let l = len as i32;
                    sc -= (p.o1 + l * p.e1).min(p.o2 + l * p.e2);
                    qi += len;
                }
                2 => {
                    let l = len as i32;
                    sc -= (p.o1 + l * p.e1).min(p.o2 + l * p.e2);
                    ti += len;
                }
                _ => panic!("unexpected op"),
            }
        }
        (sc, qi, ti)
    }

    #[test]
    fn test_wang_hash_bijection_small() {
        let mask = (1u64 << 16) - 1;
        let mut seen = vec![false; 65536];
        for k in 0..65536u64 {
            let h = wang_hash64(k, mask) as usize;
            assert!(!seen[h], "collision in Wang hash at {k}");
            seen[h] = true;
        }
    }

    #[test]
    fn test_chain_dp_isa_bit_exact() {
        let max_isa = cpu_isa_level();
        let mut rng = Lcg(12345);
        for trial in 0..50 {
            let n = 10 + (rng.next() as usize % 300);
            let mut rid_rev = Vec::with_capacity(n);
            let mut x = Vec::with_capacity(n);
            let mut y = Vec::with_capacity(n);
            let mut w = Vec::with_capacity(n);
            let mut cx = 100i32;
            let mut cy = 50i32;
            let mut rr = 0u64;
            for i in 0..n {
                if i % 90 == 0 && i > 0 {
                    rr += 1;
                    cx = 100;
                    cy = 50;
                }
                cx += 5 + (rng.next() as i32 & 63);
                cy += 5 + (rng.next() as i32 & 63);
                rid_rev.push(rr);
                x.push(cx);
                y.push(cy);
                w.push(15 + (rng.next() as i32 & 7));
            }
            let p = Mm2ChainParams {
                max_dist_x: 5000,
                max_dist_y: 5000,
                bw: 500,
                max_iter: 128,
                avg_span_num: 15,
            };
            let mut f0 = vec![0i32; n];
            let mut p0 = vec![-1i32; n];
            chain_dp_with_isa(0, &rid_rev, &x, &y, &w, &p, &mut f0, &mut p0);

            for isa in 1..=max_isa {
                let mut f1 = vec![0i32; n];
                let mut p1 = vec![-1i32; n];
                chain_dp_with_isa(isa, &rid_rev, &x, &y, &w, &p, &mut f1, &mut p1);
                assert_eq!(f0, f1, "chain_dp score mismatch trial={trial} isa={isa}");
                assert_eq!(p0, p1, "chain_dp pred mismatch trial={trial} isa={isa}");
            }
        }
    }

    #[test]
    fn test_ksw2_extd2_isa_bit_exact_and_cigar_valid() {
        let max_isa = cpu_isa_level();
        let mut rng = Lcg(98765);
        let mut sc0 = AlignScratch::default();
        let mut sc1 = AlignScratch::default();

        for trial in 0..120 {
            let qlen = 15 + (rng.next() as usize % 220);
            let mut t_raw = rng.seq(qlen + 40);
            let mut q_raw = t_raw[5..5 + qlen].to_vec();
            for b in &mut q_raw {
                if rng.next().is_multiple_of(13) {
                    *b = rng.base();
                } else if rng.next().is_multiple_of(97) {
                    *b = b'N';
                }
            }
            if trial % 3 == 0 && q_raw.len() > 40 {
                t_raw.splice(25..25, rng.seq(18));
            }
            if trial % 4 == 0 && q_raw.len() > 40 {
                q_raw.splice(20..20, rng.seq(15));
            }
            let mut q = Vec::new();
            let mut t = Vec::new();
            encode_seq_nt4(&q_raw, &mut q);
            encode_seq_nt4(&t_raw, &mut t);

            for mode in [0i32, 1i32] {
                let p = Mm2AlignParams {
                    match_a: 2,
                    mismatch_b: 4,
                    ambig: -1,
                    o1: 4,
                    e1: 2,
                    o2: 24,
                    e2: 1,
                    zdrop: 400,
                    end_bonus: 5,
                    band: 64,
                    mode,
                };
                let (r0, c0_slice) = sc0.align_with_isa(0, &q, &t, &p);
                let c0 = c0_slice.to_vec();

                if r0.n_cigar > 0 {
                    let (check_sc, check_q, check_t) = rescore_cigar(&c0, &q, &t, &p);
                    assert_eq!(check_sc, r0.score, "CIGAR score mismatch trial={trial} mode={mode}");
                    assert_eq!(check_q as i32, r0.max_q, "CIGAR qlen mismatch trial={trial} mode={mode}");
                    assert_eq!(check_t as i32, r0.max_t, "CIGAR tlen mismatch trial={trial} mode={mode}");
                }

                for isa in 1..=max_isa {
                    let (r1, c1_slice) = sc1.align_with_isa(isa, &q, &t, &p);
                    assert_eq!(r0, r1, "KSW2 result mismatch trial={trial} mode={mode} isa={isa}");
                    assert_eq!(c0.as_slice(), c1_slice, "KSW2 cigar mismatch trial={trial} mode={mode} isa={isa}");
                }
            }
        }
    }

    #[test]
    fn test_end_to_end_mapping_presets_and_determinism() {
        let mut rng = Lcg(424242);
        let ref_seq = rng.seq(20_000);
        let ref_rec = vec![SeqRecord {
            name: "chr1".to_string(),
            seq: ref_seq.clone(),
            qual: None,
        }];

        let mut q_fwd = ref_seq[3000..4500].to_vec();
        for i in (50..1450).step_by(40) {
            q_fwd[i] = match q_fwd[i] {
                b'A' => b'C',
                b'C' => b'G',
                b'G' => b'T',
                _ => b'A',
            };
        }
        q_fwd.splice(500..500, b"GG".iter().copied());
        q_fwd.drain(900..903);

        let q_rev = revcomp_ascii(&ref_seq[10000..11500]);
        let queries = vec![
            SeqRecord {
                name: "read_plus".to_string(),
                seq: q_fwd,
                qual: None,
            },
            SeqRecord {
                name: "read_minus".to_string(),
                seq: q_rev,
                qual: None,
            },
        ];

        for preset in ["map-ont", "map-pb", "map-hifi", "asm5", "asm20"] {
            let mut cfg = Config::default();
            cfg.apply_preset(preset).unwrap();
            cfg.out_sam = true;
            cfg.md_tag = true;
            cfg.cs_mode = cli::CsMode::Short;

            let idx1 = MinimizerIndex::build(&ref_rec, cfg.k, cfg.w, cfg.hpc, cfg.occ_frac, None, 1);
            let idx4 = MinimizerIndex::build(&ref_rec, cfg.k, cfg.w, cfg.hpc, cfg.occ_frac, None, 4);
            assert_eq!(idx1.ht_keys, idx4.ht_keys, "index keys non-deterministic for {preset}");
            assert_eq!(idx1.ht_vals, idx4.ht_vals, "index vals non-deterministic for {preset}");
            assert_eq!(idx1.positions, idx4.positions, "index pos non-deterministic for {preset}");

            let mut q_nt4 = Vec::new();
            let mut q_anc = Vec::new();
            for rec in &queries {
                let mut nt4 = Vec::new();
                encode_seq_nt4(&rec.seq, &mut nt4);
                let mut mins = Vec::new();
                let mut qa = QueryAnchors::default();
                collect_anchors_for_query(&idx1, &nt4, &mut mins, &mut qa);
                q_nt4.push(nt4);
                q_anc.push(qa);
            }
            let (f1, p1) = run_chain_dp_batch(&q_anc, &cfg, idx1.k as i32, None, 1).unwrap();
            let (f4, p4) = run_chain_dp_batch(&q_anc, &cfg, idx1.k as i32, None, 4).unwrap();
            assert_eq!(f1, f4);
            assert_eq!(p1, p4);

            let chains: Vec<Vec<Chain>> = (0..2)
                .map(|i| {
                    extract_and_classify_chains(
                        &q_anc[i],
                        &f1[i],
                        &p1[i],
                        q_nt4[i].len() as i32,
                        &cfg,
                        idx1.k as i32,
                    )
                })
                .collect();
            let hits1 = align_chains_batch(&idx1, &q_nt4, &chains, &cfg, None, 1).unwrap();
            let hits4 = align_chains_batch(&idx1, &q_nt4, &chains, &cfg, None, 4).unwrap();

            assert!(!hits1[0].is_empty(), "plus read unmapped for {preset}");
            assert!(!hits1[1].is_empty(), "minus read unmapped for {preset}");
            assert!(!hits1[0][0].rev, "plus read wrong strand for {preset}");
            assert!(hits1[1][0].rev, "minus read wrong strand for {preset}");
            assert!((hits1[0][0].t_start - 3000).abs() <= 5, "plus pos off for {preset}: {}", hits1[0][0].t_start);
            assert!((hits1[1][0].t_start - 10000).abs() <= 5, "minus pos off for {preset}: {}", hits1[1][0].t_start);
            assert!(hits1[0][0].nm <= 45, "unexpectedly high NM={} for {preset}", hits1[0][0].nm);
            assert_eq!(hits1[0][0].cigar, hits4[0][0].cigar);
            assert_eq!(hits1[1][0].cigar, hits4[1][0].cigar);
        }
    }

    #[test]
    fn test_mmi_roundtrip_and_sr_paired_end() {
        let mut rng = Lcg(77777);
        let ref_seq = rng.seq(10_000);
        let ref_rec = vec![SeqRecord {
            name: "chr1".to_string(),
            seq: ref_seq.clone(),
            qual: None,
        }];
        let mut cfg = Config::default();
        cfg.apply_preset("sr").unwrap();
        cfg.out_sam = true;

        let idx = MinimizerIndex::build(&ref_rec, cfg.k, cfg.w, cfg.hpc, cfg.occ_frac, None, 2);
        let tmp_base = std::env::var("TMPDIR").unwrap_or_else(|_| "/var/tmp".to_string());
        let mmi_path = std::path::PathBuf::from(tmp_base)
            .join(format!("mm2_fast_test_{}.mmi", std::process::id()));
        idx.save_mmi(&mmi_path).unwrap();
        let idx2 = MinimizerIndex::load_mmi(&mmi_path).unwrap();
        let _ = std::fs::remove_file(&mmi_path);

        assert_eq!(idx.k, idx2.k);
        assert_eq!(idx.w, idx2.w);
        assert_eq!(idx.ht_keys, idx2.ht_keys);
        assert_eq!(idx.ht_vals, idx2.ht_vals);
        assert_eq!(idx.positions, idx2.positions);

        // Paired-end FR fragment [2000..2380)
        let r1_seq = ref_seq[2000..2150].to_vec();
        let r2_seq = revcomp_ascii(&ref_seq[2230..2380]);
        let mut q1_nt4 = Vec::new();
        let mut q2_nt4 = Vec::new();
        encode_seq_nt4(&r1_seq, &mut q1_nt4);
        encode_seq_nt4(&r2_seq, &mut q2_nt4);
        let mut mins = Vec::new();
        let mut qa1 = QueryAnchors::default();
        let mut qa2 = QueryAnchors::default();
        collect_anchors_for_query(&idx2, &q1_nt4, &mut mins, &mut qa1);
        collect_anchors_for_query(&idx2, &q2_nt4, &mut mins, &mut qa2);
        let (fs, ps) = run_chain_dp_batch(&[qa1.clone(), qa2.clone()], &cfg, idx2.k as i32, None, 1).unwrap();
        let mut c1 = extract_and_classify_chains(&qa1, &fs[0], &ps[0], 150, &cfg, idx2.k as i32);
        let mut c2 = extract_and_classify_chains(&qa2, &fs[1], &ps[1], 150, &cfg, idx2.k as i32);
        let pair = select_best_sr_pair(&mut c1, &mut c2, cfg.max_frag_len);
        assert!(pair.is_some(), "expected concordant SR pair");
        let hits = align_chains_batch(&idx2, &[q1_nt4, q2_nt4], &[c1, c2], &cfg, None, 1).unwrap();
        assert_eq!(hits[0][0].t_start, 2000);
        assert_eq!(hits[1][0].t_start, 2230);
        assert_eq!(hits[0][0].nm, 0);
        assert_eq!(hits[1][0].nm, 0);
    }

    #[test]
    fn test_cli_fail_closed() {
        for bad in [
            vec!["minimap2-fast", "-x", "splice", "ref.fa", "q.fa"],
            vec!["minimap2-fast", "-x", "splice:hq", "ref.fa", "q.fa"],
            vec!["minimap2-fast", "-x", "unknown-preset", "ref.fa", "q.fa"],
            vec!["minimap2-fast", "-k", "3", "ref.fa", "q.fa"],
            vec!["minimap2-fast", "-t", "0", "ref.fa", "q.fa"],
            vec!["minimap2-fast", "--device", "tpu", "ref.fa", "q.fa"],
        ] {
            let args: Vec<String> = bad.into_iter().map(String::from).collect();
            assert!(cli::parse_args(&args).is_err(), "expected error for {:?}", args);
        }
    }
}
