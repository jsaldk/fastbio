use blastmask_fast::cli::{self, Config, DeviceMode, OutFmt, Program};
use blastmask_fast::dust::{self, DustParams, DustScratch};
use blastmask_fast::fasta::{self, FastaArena, FastaChunkReader};
use blastmask_fast::format::{self, FormatScratch};
use blastmask_fast::gpu::CudaBackend;
use blastmask_fast::seg::{self, SegParams, SegScratch};
use blastmask_fast::simd::SimdLevel;
use std::collections::{BTreeMap, VecDeque};
use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::process;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

fn run_seg_cpu(
    arena: &FastaArena,
    params: &SegParams,
    simd_level: SimdLevel,
    threads: usize,
) -> Vec<Vec<(u32, u32)>> {
    let n = arena.len();
    let mut results: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
    if n == 0 {
        return results;
    }
    if threads <= 1 || n < 64 {
        let mut scratch = SegScratch::new();
        for (i, slot) in results.iter_mut().enumerate().take(n) {
            *slot = seg::mask_protein(arena.seq(i), params, simd_level, &mut scratch);
        }
        return results;
    }

    let next_idx = AtomicUsize::new(0);
    let chunk = 256usize;
    let n_workers = threads.min(n.div_ceil(chunk));
    let results_ptr = results.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let next_ref = &next_idx;
            s.spawn(move || {
                let mut scratch = SegScratch::new();
                loop {
                    let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + chunk).min(n);
                    for i in start..end {
                        let ivs = seg::mask_protein(arena.seq(i), params, simd_level, &mut scratch);
                        unsafe {
                            let slot = (results_ptr as *mut Vec<(u32, u32)>).add(i);
                            *slot = ivs;
                        }
                    }
                }
            });
        }
    });
    results
}

fn run_dust_cpu(
    arena: &FastaArena,
    params: DustParams,
    simd_level: SimdLevel,
    threads: usize,
) -> Vec<Vec<(u32, u32)>> {
    let n = arena.len();
    let mut results: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
    if n == 0 {
        return results;
    }
    if threads <= 1 {
        let mut scratch = DustScratch::new();
        for (i, slot) in results.iter_mut().enumerate().take(n) {
            *slot = dust::mask_dna_sequence_with_scratch(
                arena.seq(i),
                params,
                simd_level,
                1,
                &mut scratch,
            );
        }
        return results;
    }
    if n == 1 {
        results[0] = dust::mask_dna_sequence(arena.seq(0), params, simd_level, threads);
        return results;
    }
    if n >= threads * 2 {
        let next_idx = AtomicUsize::new(0);
        let results_ptr = results.as_mut_ptr() as usize;
        let n_workers = threads.min(n);
        std::thread::scope(|s| {
            for _ in 0..n_workers {
                let next_ref = &next_idx;
                s.spawn(move || {
                    let mut scratch = DustScratch::new();
                    loop {
                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let ivs = dust::mask_dna_sequence_with_scratch(
                            arena.seq(i),
                            params,
                            simd_level,
                            1,
                            &mut scratch,
                        );
                        unsafe {
                            let slot = (results_ptr as *mut Vec<(u32, u32)>).add(i);
                            *slot = ivs;
                        }
                    }
                });
            }
        });
    } else {
        let mut scratch = DustScratch::new();
        for (i, slot) in results.iter_mut().enumerate().take(n) {
            *slot = dust::mask_dna_sequence_with_scratch(
                arena.seq(i),
                params,
                simd_level,
                threads,
                &mut scratch,
            );
        }
    }
    results
}

fn run_seg_gpu(
    backend: &CudaBackend,
    arena: &FastaArena,
    params: &SegParams,
    simd_level: SimdLevel,
    threads: usize,
) -> Result<Vec<Vec<(u32, u32)>>, String> {
    let n = arena.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let gpu_max_len: u32 = 2_048;
    let can_gpu_all = params.window <= 64 && arena.seq_lens.iter().all(|&l| l <= gpu_max_len);

    if !can_gpu_all {
        if params.window > 64 {
            return Ok(run_seg_cpu(arena, params, simd_level, threads));
        }
        let mut results = vec![Vec::new(); n];
        let mut gpu_ids = Vec::with_capacity(n);
        let mut gpu_offsets = Vec::with_capacity(n);
        let mut gpu_lens = Vec::with_capacity(n);
        let mut cpu_ids = Vec::new();
        for i in 0..n {
            if arena.seq_lens[i] <= gpu_max_len {
                gpu_ids.push(i);
                gpu_offsets.push(arena.seq_offsets[i]);
                gpu_lens.push(arena.seq_lens[i]);
            } else {
                cpu_ids.push(i);
            }
        }
        let mut gpu_res: Result<Vec<(u32, u32, u32)>, String> = Ok(Vec::new());
        let mut cpu_res: Vec<Vec<(u32, u32)>> = vec![Vec::new(); cpu_ids.len()];
        let cpu_res_ptr = cpu_res.as_mut_ptr() as usize;
        let cpu_ids_ref = &cpu_ids;
        let gpu_offsets_ref = &gpu_offsets;
        let gpu_lens_ref = &gpu_lens;

        std::thread::scope(|s| {
            let cpu_handle = s.spawn(move || {
                let n_cpu = cpu_ids_ref.len();
                let n_workers = threads.max(4).min(n_cpu.max(1));
                let next = AtomicUsize::new(0);
                std::thread::scope(|s2| {
                    for _ in 0..n_workers {
                        let next_ref = &next;
                        s2.spawn(move || {
                            let mut scratch = SegScratch::new();
                            loop {
                                let k = next_ref.fetch_add(1, Ordering::Relaxed);
                                if k >= n_cpu {
                                    break;
                                }
                                let ivs = seg::mask_protein(
                                    arena.seq(cpu_ids_ref[k]),
                                    params,
                                    simd_level,
                                    &mut scratch,
                                );
                                unsafe {
                                    *(cpu_res_ptr as *mut Vec<(u32, u32)>).add(k) = ivs;
                                }
                            }
                        });
                    }
                });
            });

            if !gpu_ids.is_empty() {
                gpu_res = backend.seg_batch(
                    &arena.seqs,
                    gpu_offsets_ref,
                    gpu_lens_ref,
                    params.window,
                    params.locut,
                    params.hicut,
                );
            }
            let _ = cpu_handle.join();
        });

        let hits = gpu_res?;
        if !gpu_ids.is_empty() {
            let mut per = vec![Vec::new(); gpu_ids.len()];
            for (sid, from, to) in hits {
                per[sid as usize].push((from, to));
            }
            for (local_i, ivs) in per.into_iter().enumerate() {
                results[gpu_ids[local_i]] = ivs;
            }
        }
        for (k, ivs) in cpu_res.into_iter().enumerate() {
            results[cpu_ids[k]] = ivs;
        }
        return Ok(results);
    }

    let hits = backend.seg_batch(
        &arena.seqs,
        &arena.seq_offsets,
        &arena.seq_lens,
        params.window,
        params.locut,
        params.hicut,
    )?;
    let mut results = vec![Vec::new(); n];
    for (sid, from, to) in hits {
        results[sid as usize].push((from, to));
    }
    Ok(results)
}

fn run_dust_gpu(
    backend: &CudaBackend,
    arena: &FastaArena,
    params: DustParams,
    simd_level: SimdLevel,
    threads: usize,
) -> Result<Vec<Vec<(u32, u32)>>, String> {
    let n = arena.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if params.window > 128 {
        return Ok(run_dust_cpu(arena, params, simd_level, threads));
    }

    let mut results = vec![Vec::new(); n];
    let mut gpu_ids = Vec::with_capacity(n);
    let mut gpu_offsets = Vec::with_capacity(n);
    let mut gpu_lens = Vec::with_capacity(n);
    let mut cpu_ids = Vec::new();
    for i in 0..n {
        let s = arena.seq(i);
        let has_n = s.iter().any(|&b| b == b'N' || b == b'n' || b == b'-');
        if !has_n && s.len() >= 3 {
            gpu_ids.push(i);
            gpu_offsets.push(arena.seq_offsets[i]);
            gpu_lens.push(arena.seq_lens[i]);
        } else if has_n {
            cpu_ids.push(i);
        }
    }

    if !gpu_ids.is_empty() {
        let hits = backend.dust_batch(
            &arena.seqs,
            &gpu_offsets,
            &gpu_lens,
            params.window,
            params.level,
        )?;
        let mut per = vec![Vec::new(); gpu_ids.len()];
        for (sid, from, to) in hits {
            per[sid as usize].push((from, to));
        }
        let linker = params.linker as u32;
        for (local_i, mut ivs) in per.into_iter().enumerate() {
            if ivs.len() > 1 {
                ivs.sort_unstable();
                dust::merge_intervals(&mut ivs, linker);
            }
            results[gpu_ids[local_i]] = ivs;
        }
    }
    for i in cpu_ids {
        results[i] = dust::mask_dna_sequence(arena.seq(i), params, simd_level, threads);
    }
    Ok(results)
}

enum MaskParams {
    Seg(SegParams),
    Dust(DustParams),
}

struct WorkerScratch {
    arena: FastaArena,
    seg: SegScratch,
    dust: DustScratch,
    ivs: Vec<(u32, u32)>,
    fmt: FormatScratch,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            arena: FastaArena::with_capacity(1 << 20),
            seg: SegScratch::new(),
            dust: DustScratch::new(),
            ivs: Vec::with_capacity(32),
            fmt: FormatScratch::new(),
        }
    }
}

/// Parse, mask, and format one complete-record raw FASTA chunk into `out_buf`.
#[allow(clippy::too_many_arguments)]
fn process_chunk(
    raw: &[u8],
    base_record_idx: usize,
    cfg: &Config,
    params: &MaskParams,
    simd_level: SimdLevel,
    intra_dust_threads: usize,
    scratch: &mut WorkerScratch,
    out_buf: &mut Vec<u8>,
) -> Result<(), String> {
    fasta::parse_fasta_into(raw, &mut scratch.arena, simd_level)?;
    out_buf.clear();
    let n = scratch.arena.len();
    let mut emitted_in_buf = false;

    match params {
        MaskParams::Seg(seg_p) => {
            for i in 0..n {
                seg::mask_protein_into(
                    scratch.arena.seq(i),
                    seg_p,
                    simd_level,
                    &mut scratch.seg,
                    &mut scratch.ivs,
                );
                format::format_one_record(
                    out_buf,
                    scratch.arena.header(i),
                    scratch.arena.seq(i),
                    &scratch.ivs,
                    base_record_idx + i,
                    cfg,
                    simd_level,
                    &mut scratch.fmt,
                    &mut emitted_in_buf,
                );
            }
        }
        MaskParams::Dust(dust_p) => {
            let dust_threads = if n == 1 { intra_dust_threads } else { 1 };
            for i in 0..n {
                dust::mask_dna_sequence_into(
                    scratch.arena.seq(i),
                    *dust_p,
                    simd_level,
                    dust_threads,
                    &mut scratch.dust,
                    &mut scratch.ivs,
                );
                format::format_one_record(
                    out_buf,
                    scratch.arena.header(i),
                    scratch.arena.seq(i),
                    &scratch.ivs,
                    base_record_idx + i,
                    cfg,
                    simd_level,
                    &mut scratch.fmt,
                    &mut emitted_in_buf,
                );
            }
        }
    }
    Ok(())
}

/// Bounded-memory single-threaded streaming execution.
fn run_cpu_streaming_1t<W: Write>(
    cfg: &Config,
    params: &MaskParams,
    simd_level: SimdLevel,
    out: &mut W,
) -> Result<(), String> {
    let reader = fasta::open_input_reader(&cfg.input)
        .map_err(|e| format!("failed to read input `{}`: {e}", cfg.input))?;
    let mut chunker = FastaChunkReader::new(reader);
    let mut raw = Vec::with_capacity(1 << 20);
    let mut out_buf = Vec::with_capacity(1 << 20);
    let mut scratch = WorkerScratch::new();
    let mut base_idx = 0usize;
    let mut emitted_any = false;

    format::write_stream_header(out, cfg)
        .map_err(|e| format!("failed to write output header: {e}"))?;

    while chunker
        .next_chunk(&mut raw, 1 << 20)
        .map_err(|e| format!("failed to read input `{}`: {e}", cfg.input))?
    {
        process_chunk(
            &raw,
            base_idx,
            cfg,
            params,
            simd_level,
            1,
            &mut scratch,
            &mut out_buf,
        )?;
        base_idx += scratch.arena.len();
        format::write_formatted_chunk(out, &out_buf, cfg, &mut emitted_any)
            .map_err(|e| format!("failed to write output: {e}"))?;
    }

    format::write_stream_footer(out, cfg, emitted_any)
        .map_err(|e| format!("failed to write output footer: {e}"))?;
    out.flush()
        .map_err(|e| format!("failed to flush output: {e}"))?;
    Ok(())
}

struct WorkItem {
    batch_id: usize,
    base_record_idx: usize,
    raw: Vec<u8>,
}

struct ReadyItem {
    batch_id: usize,
    out: Vec<u8>,
}

struct WorkQueueState {
    queue: VecDeque<WorkItem>,
    closed: bool,
}

struct OutQueueState {
    ready: BTreeMap<usize, Vec<u8>>,
    next_write: usize,
    workers_left: usize,
}

/// Bounded-memory pipelined multi-threaded streaming execution:
/// reader -> bounded work queue -> parallel parse+mask+format workers -> ordered writer.
/// Zero busy-spin barriers (condvar-driven), safe under `taskset -c 0` oversubscription.
fn run_cpu_streaming_mt<W: Write>(
    cfg: &Config,
    params: &MaskParams,
    simd_level: SimdLevel,
    out: &mut W,
) -> Result<(), String> {
    let reader = fasta::open_input_reader(&cfg.input)
        .map_err(|e| format!("failed to read input `{}`: {e}", cfg.input))?;

    format::write_stream_header(out, cfg)
        .map_err(|e| format!("failed to write output header: {e}"))?;

    let n_workers = cfg.threads.max(1);
    let max_in_flight = (n_workers * 2).clamp(4, 32);
    let target_chunk = if cfg.program == Program::Dustmasker {
        1 << 20
    } else {
        2 << 20
    };
    let needs_global_idx = matches!(
        cfg.outfmt,
        OutFmt::MaskInfoAsn1Text | OutFmt::SeqLocAsn1Text
    );

    let work_q = (
        Mutex::new(WorkQueueState {
            queue: VecDeque::with_capacity(max_in_flight),
            closed: false,
        }),
        Condvar::new(), // workers wait for work
        Condvar::new(), // producer waits for queue space
    );
    let out_q = (
        Mutex::new(OutQueueState {
            ready: BTreeMap::new(),
            next_write: 0,
            workers_left: n_workers,
        }),
        Condvar::new(), // writer waits for next_write
        Condvar::new(), // workers wait for bounded ready buffer
    );
    let raw_pool: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::with_capacity(max_in_flight));
    let out_pool: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::with_capacity(max_in_flight));
    let abort = AtomicBool::new(false);
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    let record_err = |msg: String| {
        let mut g = first_err.lock().unwrap();
        if g.is_none() {
            *g = Some(msg);
        }
        abort.store(true, Ordering::Release);
        work_q.1.notify_all();
        work_q.2.notify_all();
        out_q.1.notify_all();
        out_q.2.notify_all();
    };

    let mut emitted_any = false;

    std::thread::scope(|s| {
        // Producer thread: reads raw FASTA chunks split at `\n>` boundaries.
        let producer = s.spawn(|| {
            let mut chunker = FastaChunkReader::new(reader);
            let mut batch_id = 0usize;
            let mut base_idx = 0usize;

            loop {
                if abort.load(Ordering::Acquire) {
                    break;
                }
                let mut raw = {
                    let mut p = raw_pool.lock().unwrap();
                    p.pop().unwrap_or_else(|| Vec::with_capacity(target_chunk + 65536))
                };
                match chunker.next_chunk(&mut raw, target_chunk) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => {
                        record_err(format!("failed to read input `{}`: {e}", cfg.input));
                        break;
                    }
                }
                let rec_count = if needs_global_idx {
                    fasta::count_records_in_chunk(&raw, simd_level)
                } else {
                    0
                };
                let item = WorkItem {
                    batch_id,
                    base_record_idx: base_idx,
                    raw,
                };
                batch_id += 1;
                base_idx += rec_count;

                let mut st = work_q.0.lock().unwrap();
                while st.queue.len() >= max_in_flight && !abort.load(Ordering::Acquire) {
                    st = work_q.2.wait(st).unwrap();
                }
                if abort.load(Ordering::Acquire) {
                    break;
                }
                st.queue.push_back(item);
                work_q.1.notify_one();
            }

            let mut st = work_q.0.lock().unwrap();
            st.closed = true;
            work_q.1.notify_all();
        });

        // Worker threads: parse, mask, and format chunks in parallel.
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            workers.push(s.spawn(|| {
                let mut scratch = WorkerScratch::new();
                loop {
                    let item = {
                        let mut st = work_q.0.lock().unwrap();
                        loop {
                            if abort.load(Ordering::Acquire) {
                                break None;
                            }
                            if let Some(it) = st.queue.pop_front() {
                                work_q.2.notify_one();
                                break Some(it);
                            }
                            if st.closed {
                                break None;
                            }
                            st = work_q.1.wait(st).unwrap();
                        }
                    };
                    let Some(item) = item else {
                        break;
                    };

                    let mut out_buf = {
                        let mut p = out_pool.lock().unwrap();
                        p.pop().unwrap_or_else(|| Vec::with_capacity(1 << 20))
                    };
                    let res = process_chunk(
                        &item.raw,
                        item.base_record_idx,
                        cfg,
                        params,
                        simd_level,
                        n_workers,
                        &mut scratch,
                        &mut out_buf,
                    );
                    // Recycle `item.raw` unless it was a giant single-record buffer (> 16 MiB).
                    if item.raw.capacity() <= 16 << 20 {
                        let mut p = raw_pool.lock().unwrap();
                        if p.len() < max_in_flight {
                            p.push(item.raw);
                        }
                    }

                    if let Err(e) = res {
                        record_err(e);
                        break;
                    }

                    let mut ost = out_q.0.lock().unwrap();
                    while ost.ready.len() >= max_in_flight
                        && item.batch_id != ost.next_write
                        && !abort.load(Ordering::Acquire)
                    {
                        ost = out_q.2.wait(ost).unwrap();
                    }
                    if abort.load(Ordering::Acquire) {
                        break;
                    }
                    let ready_item = ReadyItem {
                        batch_id: item.batch_id,
                        out: out_buf,
                    };
                    ost.ready.insert(ready_item.batch_id, ready_item.out);
                    if ready_item.batch_id == ost.next_write {
                        out_q.1.notify_one();
                    }
                }

                let mut ost = out_q.0.lock().unwrap();
                ost.workers_left -= 1;
                if ost.workers_left == 0 {
                    out_q.1.notify_one();
                }
            }));
        }

        // Main thread acts as ordered writer (zero extra thread, direct access to `out`).
        loop {
            let chunk = {
                let mut ost = out_q.0.lock().unwrap();
                loop {
                    if abort.load(Ordering::Acquire) {
                        break None;
                    }
                    let next_id = ost.next_write;
                    if let Some(buf) = ost.ready.remove(&next_id) {
                        ost.next_write += 1;
                        out_q.2.notify_all();
                        break Some(buf);
                    }
                    if ost.workers_left == 0 {
                        break None;
                    }
                    ost = out_q.1.wait(ost).unwrap();
                }
            };
            let Some(buf) = chunk else {
                break;
            };
            if let Err(e) = format::write_formatted_chunk(out, &buf, cfg, &mut emitted_any) {
                record_err(format!("failed to write output: {e}"));
                break;
            }
            if buf.capacity() <= 16 << 20 {
                let mut p = out_pool.lock().unwrap();
                if p.len() < max_in_flight {
                    p.push(buf);
                }
            }
        }

        let _ = producer.join();
        for w in workers {
            let _ = w.join();
        }
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }

    format::write_stream_footer(out, cfg, emitted_any)
        .map_err(|e| format!("failed to write output footer: {e}"))?;
    out.flush()
        .map_err(|e| format!("failed to flush output: {e}"))?;
    Ok(())
}

fn run(cfg: &Config) -> Result<(), String> {
    let simd_level = SimdLevel::from_override(cfg.simd_override);

    // Resolve GPU backend ONLY if requested (`--device gpu` or `--device auto`).
    // In default `--device cpu`, ZERO dlopen calls happen!
    let gpu_backend = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(CudaBackend::try_load()?),
        DeviceMode::Auto => CudaBackend::try_load().ok(),
    };

    if let Some(ref backend) = gpu_backend {
        let raw = fasta::read_input_bytes(&cfg.input)
            .map_err(|e| format!("failed to read input `{}`: {e}", cfg.input))?;
        let mut arena = FastaArena::with_capacity(raw.len());
        fasta::parse_fasta_into(&raw, &mut arena, simd_level)?;
        drop(raw);

        let masks = match cfg.program {
            Program::Segmasker => {
                let params = SegParams::new(cfg.seg_window, cfg.seg_locut, cfg.seg_hicut);
                run_seg_gpu(backend, &arena, &params, simd_level, cfg.threads)?
            }
            Program::Dustmasker => {
                let params = DustParams::new(cfg.dust_window, cfg.dust_level, cfg.dust_linker);
                run_dust_gpu(backend, &arena, params, simd_level, cfg.threads)?
            }
        };

        if cfg.output == "-" {
            let stdout = io::stdout();
            let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
            format::write_results(&mut out, &arena, &masks, cfg, simd_level)
                .map_err(|e| format!("failed to write stdout: {e}"))?;
        } else {
            let f = File::create(&cfg.output)
                .map_err(|e| format!("failed to create output `{}`: {e}", cfg.output))?;
            let mut out = BufWriter::with_capacity(1 << 20, f);
            format::write_results(&mut out, &arena, &masks, cfg, simd_level)
                .map_err(|e| format!("failed to write `{}`: {e}", cfg.output))?;
        }
        return Ok(());
    }

    let params = match cfg.program {
        Program::Segmasker => MaskParams::Seg(SegParams::new(
            cfg.seg_window,
            cfg.seg_locut,
            cfg.seg_hicut,
        )),
        Program::Dustmasker => MaskParams::Dust(DustParams::new(
            cfg.dust_window,
            cfg.dust_level,
            cfg.dust_linker,
        )),
    };

    if cfg.output == "-" {
        let stdout = io::stdout();
        let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
        if cfg.threads <= 1 {
            run_cpu_streaming_1t(cfg, &params, simd_level, &mut out)
        } else {
            run_cpu_streaming_mt(cfg, &params, simd_level, &mut out)
        }
    } else {
        let f = File::create(&cfg.output)
            .map_err(|e| format!("failed to create output `{}`: {e}", cfg.output))?;
        let mut out = BufWriter::with_capacity(1 << 20, f);
        if cfg.threads <= 1 {
            run_cpu_streaming_1t(cfg, &params, simd_level, &mut out)
        } else {
            run_cpu_streaming_mt(cfg, &params, simd_level, &mut out)
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cfg = match cli::parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("blastmask-fast error: {e}");
            process::exit(1);
        }
    };
    if cfg.print_help {
        print!("{}", cli::help_text(cfg.program));
        return;
    }
    if cfg.print_version {
        print!("{}", cli::version_text(cfg.program));
        return;
    }
    if let Err(e) = run(&cfg) {
        eprintln!("blastmask-fast error: {e}");
        process::exit(1);
    }
}
