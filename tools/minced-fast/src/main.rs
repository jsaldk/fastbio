use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use minced_fast::cli::{self, CliAction, Config, DeviceMode};
use minced_fast::crt::{self, CrtParams};
use minced_fast::fasta::{self, FastaStore};
use minced_fast::format::{self, SeqCrisprResult};
use minced_fast::gpu::CudaBackend;
use minced_fast::simd;

fn detect_single_contig_parallel(seq: &[u8], params: CrtParams, threads: usize) -> Vec<crt::CrisprArray> {
    let k = params.search_wl;
    let step = params.step();
    let d_min = params.d_min();
    let d_max = params.d_max();
    if seq.len() < d_min + k {
        return Vec::new();
    }
    let valid_excl = seq.len() - d_min - k + 1;
    let n_threads = threads.max(1);
    if n_threads == 1 || seq.len() < 262_144 {
        let mut scratch = Vec::new();
        return crt::detect_contig_cpu(seq, params, &mut scratch);
    }

    // Partition [0, valid_excl) into stride-aligned chunks, scan in parallel, merge in order.
    let total_strides = valid_excl.div_ceil(step);
    let strides_per_thread = total_strides.div_ceil(n_threads);
    let mut part_hits: Vec<Vec<u32>> = vec![Vec::new(); n_threads];

    std::thread::scope(|s| {
        for (t_idx, slot) in part_hits.iter_mut().enumerate() {
            let s_start = t_idx * strides_per_thread * step;
            let s_end = ((t_idx + 1) * strides_per_thread * step).min(valid_excl);
            if s_start >= valid_excl {
                continue;
            }
            s.spawn(move || {
                simd::scan_contig_range(seq, s_start, s_end, k, step, d_min, d_max, slot);
            });
        }
    });

    let total_hits: usize = part_hits.iter().map(|v| v.len()).sum();
    let mut merged = Vec::with_capacity(total_hits);
    for v in &part_hits {
        merged.extend_from_slice(v);
    }
    crt::detect_from_seeds(seq, &merged, params)
}

fn run_cpu_parallel(store: &FastaStore, params: CrtParams, threads: usize) -> Vec<SeqCrisprResult> {
    let n = store.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let m = &store.records[0];
        let seq = store.seq(0);
        let t0 = Instant::now();
        let arrays = detect_single_contig_parallel(seq, params, threads);
        let elapsed_ms = t0.elapsed().as_millis();
        return vec![SeqCrisprResult {
            seq_id: m.id.clone(),
            seq_len: seq.len(),
            arrays,
            elapsed_ms,
        }];
    }

    let n_threads = threads.max(1).min(n);
    if n_threads == 1 {
        let mut scratch = simd::SeedScratch::default();
        return (0..n)
            .map(|idx| {
                let m = &store.records[idx];
                let seq = store.seq(idx);
                let t0 = Instant::now();
                let arrays = crt::detect_contig_cpu_scratch(seq, params, &mut scratch);
                let elapsed_ms = t0.elapsed().as_millis();
                SeqCrisprResult {
                    seq_id: m.id.clone(),
                    seq_len: seq.len(),
                    arrays,
                    elapsed_ms,
                }
            })
            .collect();
    }

    // Sort work order descending by contig length (longest-processing-time-first) to avoid tail stragglers
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        let la = store.records[a].end - store.records[a].start;
        let lb = store.records[b].end - store.records[b].start;
        lb.cmp(&la)
    });

    let next_idx = AtomicUsize::new(0);
    let mut results: Vec<Option<SeqCrisprResult>> = (0..n).map(|_| None).collect();
    let res_ptr = results.as_mut_ptr() as usize;
    let order_ref = &order;

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_idx;
            s.spawn(move || {
                let mut scratch = simd::SeedScratch::default();
                loop {
                    let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                    if pos >= n {
                        break;
                    }
                    let idx = order_ref[pos];
                    let m = &store.records[idx];
                    let seq = store.seq(idx);
                    let t0 = Instant::now();
                    let arrays = crt::detect_contig_cpu_scratch(seq, params, &mut scratch);
                    let elapsed_ms = t0.elapsed().as_millis();
                    let out = SeqCrisprResult {
                        seq_id: m.id.clone(),
                        seq_len: seq.len(),
                        arrays,
                        elapsed_ms,
                    };
                    // SAFETY: each `idx` is claimed exclusively by one worker via fetch_add.
                    unsafe {
                        *(res_ptr as *mut Option<SeqCrisprResult>).add(idx) = Some(out);
                    }
                }
            });
        }
    });

    results.into_iter().map(|r| r.unwrap()).collect()
}

fn run_gpu_hybrid(
    backend: &CudaBackend,
    store: &FastaStore,
    params: CrtParams,
    threads: usize,
) -> Result<Vec<SeqCrisprResult>, String> {
    let n = store.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let k = params.search_wl;
    let step = params.step();
    let d_min = params.d_min();
    let d_max = params.d_max();

    // Process in <= 128 MB contiguous batches directly from store.buf (zero host copy!).
    const MAX_BATCH_BYTES: usize = 128 * 1024 * 1024;
    let mut all_results: Vec<SeqCrisprResult> = Vec::with_capacity(n);

    let mut batch_start = 0usize;
    while batch_start < n {
        let t_batch = Instant::now();
        let byte_base = store.records[batch_start].start;
        let mut batch_end = batch_start;
        let mut byte_end = byte_base;
        while batch_end < n {
            let m = &store.records[batch_end];
            let clen = m.end - m.start;
            if batch_end > batch_start && (m.end - byte_base) > MAX_BATCH_BYTES {
                break;
            }
            if clen > u32::MAX as usize {
                return Err("contig exceeds 4 GiB GPU index limit".to_string());
            }
            byte_end = m.end;
            batch_end += 1;
        }

        let batch_n = batch_end - batch_start;
        let flat_slice = &store.buf[byte_base..byte_end];
        let mut offsets = Vec::with_capacity(batch_n);
        let mut lens = Vec::with_capacity(batch_n);
        for m in &store.records[batch_start..batch_end] {
            offsets.push((m.start - byte_base) as u64);
            lens.push((m.end - m.start) as u32);
        }

        let sorted_hits = backend.scan_batch(flat_slice, &offsets, &lens, k, step, d_min, d_max)?;

        let mut ranges: Vec<(usize, usize)> = vec![(0, 0); batch_n];
        let mut cur = 0usize;
        for (c, range_slot) in ranges.iter_mut().enumerate().take(batch_n) {
            let start = cur;
            while cur < sorted_hits.len() && sorted_hits[cur].0 as usize == c {
                cur += 1;
            }
            *range_slot = (start, cur);
        }

        let gpu_ms = t_batch.elapsed().as_millis();
        let n_threads = threads.max(1).min(batch_n);

        if n_threads == 1 {
            let mut pos_buf = Vec::new();
            for (c, &(hs, he)) in ranges.iter().enumerate().take(batch_n) {
                let idx = batch_start + c;
                let m = &store.records[idx];
                let seq = store.seq(idx);
                pos_buf.clear();
                pos_buf.extend(sorted_hits[hs..he].iter().map(|&(_, p)| p));
                let t0 = Instant::now();
                let arrays = crt::detect_from_seeds(seq, &pos_buf, params);
                let elapsed_ms = t0.elapsed().as_millis() + if c == 0 { gpu_ms } else { 0 };
                all_results.push(SeqCrisprResult {
                    seq_id: m.id.clone(),
                    seq_len: seq.len(),
                    arrays,
                    elapsed_ms,
                });
            }
        } else {
            let next_idx = AtomicUsize::new(0);
            let mut batch_res: Vec<Option<SeqCrisprResult>> = (0..batch_n).map(|_| None).collect();
            let res_ptr = batch_res.as_mut_ptr() as usize;
            let hits_ref = &sorted_hits;
            let ranges_ref = &ranges;

            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    let next_ref = &next_idx;
                    s.spawn(move || {
                        let mut pos_buf = Vec::new();
                        loop {
                            let c = next_ref.fetch_add(1, Ordering::Relaxed);
                            if c >= batch_n {
                                break;
                            }
                            let idx = batch_start + c;
                            let m = &store.records[idx];
                            let seq = store.seq(idx);
                            let (hs, he) = ranges_ref[c];
                            pos_buf.clear();
                            pos_buf.extend(hits_ref[hs..he].iter().map(|&(_, p)| p));
                            let t0 = Instant::now();
                            let arrays = crt::detect_from_seeds(seq, &pos_buf, params);
                            let elapsed_ms = t0.elapsed().as_millis() + if c == 0 { gpu_ms } else { 0 };
                            let out = SeqCrisprResult {
                                seq_id: m.id.clone(),
                                seq_len: seq.len(),
                                arrays,
                                elapsed_ms,
                            };
                            unsafe {
                                *(res_ptr as *mut Option<SeqCrisprResult>).add(c) = Some(out);
                            }
                        }
                    });
                }
            });

            all_results.extend(batch_res.into_iter().map(|r| r.unwrap()));
        }

        batch_start = batch_end;
    }

    Ok(all_results)
}

fn write_string_file(path: &Path, content: &str) -> io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(content.as_bytes())?;
    w.flush()
}

fn run(cfg: Config) -> Result<(), String> {
    simd::set_simd_override(cfg.simd);

    let store = fasta::read_fasta_store(&cfg.input).map_err(|e| e.to_string())?;
    let params = CrtParams {
        search_wl: cfg.search_wl,
        min_nr: cfg.min_nr,
        min_rl: cfg.min_rl,
        max_rl: cfg.max_rl,
        min_sl: cfg.min_sl,
        max_sl: cfg.max_sl,
    };

    // IMPORTANT: In default DeviceMode::Cpu, CudaBackend::try_load() is NEVER invoked!
    let results = match cfg.device {
        DeviceMode::Cpu => run_cpu_parallel(&store, params, cfg.threads),
        DeviceMode::Gpu => {
            let backend = CudaBackend::try_load()
                .map_err(|e| format!("GPU mode requested (--device gpu) but CUDA unavailable: {e}"))?;
            run_gpu_hybrid(&backend, &store, params, cfg.threads)?
        }
        DeviceMode::Auto => match CudaBackend::try_load() {
            Ok(backend) => match run_gpu_hybrid(&backend, &store, params, cfg.threads) {
                Ok(r) => r,
                Err(_) => run_cpu_parallel(&store, params, cfg.threads),
            },
            Err(_) => run_cpu_parallel(&store, params, cfg.threads),
        },
    };

    let seq_slices: Vec<&[u8]> = (0..store.len()).map(|i| store.seq(i)).collect();

    let write_txt_to_stdout = cfg.output_txt.is_none() && cfg.output_gff.is_none() && !cfg.gff;
    let write_gff_to_stdout = cfg.output_txt.is_none() && cfg.output_gff.is_none() && cfg.gff;

    if write_txt_to_stdout || cfg.output_txt.is_some() {
        let mut txt = String::new();
        format::format_txt(&results, &seq_slices, &mut txt);
        if let Some(ref p) = cfg.output_txt {
            write_string_file(p, &txt).map_err(|e| format!("Failed writing {}: {e}", p.display()))?;
        } else {
            let stdout = io::stdout();
            let mut lock = BufWriter::new(stdout.lock());
            lock.write_all(txt.as_bytes()).map_err(|e| e.to_string())?;
            lock.flush().map_err(|e| e.to_string())?;
        }
    }

    if write_gff_to_stdout || cfg.output_gff.is_some() {
        let header_per_seq = cfg.output_txt.is_some() && cfg.output_gff.is_some() && !cfg.gff;
        let mut gff = String::new();
        format::format_gff(&results, &seq_slices, cfg.gff_full, header_per_seq, &mut gff);
        if let Some(ref p) = cfg.output_gff {
            write_string_file(p, &gff).map_err(|e| format!("Failed writing {}: {e}", p.display()))?;
        } else {
            let stdout = io::stdout();
            let mut lock = BufWriter::new(stdout.lock());
            lock.write_all(gff.as_bytes()).map_err(|e| e.to_string())?;
            lock.flush().map_err(|e| e.to_string())?;
        }
    }

    if cfg.spacers {
        let mut sp = String::new();
        format::format_spacers(&results, &seq_slices, &mut sp);
        let base_path = cfg
            .output_txt
            .as_deref()
            .or(cfg.output_gff.as_deref())
            .unwrap_or(cfg.input.as_path());
        let sp_path = format::derive_spacers_path(base_path);
        write_string_file(&sp_path, &sp)
            .map_err(|e| format!("Failed writing {}: {e}", sp_path.display()))?;
    }

    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match cli::parse_args(&args) {
        Ok(CliAction::Help(code)) => {
            if code == 0 {
                print!("{}", cli::help_text());
            } else {
                eprint!("{}", cli::help_text());
            }
            process::exit(code);
        }
        Ok(CliAction::Version) => {
            print!("{}", cli::version_text());
            process::exit(0);
        }
        Ok(CliAction::Run(cfg)) => {
            if let Err(err) = run(cfg) {
                eprintln!("{err}");
                process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("{err}");
            process::exit(1);
        }
    }
}
