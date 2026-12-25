use blastmask_fast::cli::{self, Config, DeviceMode, Program};
use blastmask_fast::dust::{self, DustParams, DustScratch};
use blastmask_fast::fasta::{self, FastaArena};
use blastmask_fast::format;
use blastmask_fast::gpu::CudaBackend;
use blastmask_fast::seg::{self, SegParams, SegScratch};
use blastmask_fast::simd::SimdLevel;
use std::env;
use std::fs::File;
use std::io::{self, BufWriter};
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};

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

    // Dynamic work-stealing chunks so varying protein lengths balance cleanly across threads.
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
    // If many contigs, distribute contigs dynamically; if few huge contigs, parallelize inside each.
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
    // Send normal proteins (<= 2048 aa, >99% of SwissProt) to GPU while overlapping any
    // rare giant proteins (e.g., 34k-aa Titin) concurrently on CPU threads to eliminate GPU
    // single-thread tail stragglers.
    let gpu_max_len: u32 = 2_048;
    let can_gpu_all = params.window <= 64
        && arena.seq_lens.iter().all(|&l| l <= gpu_max_len);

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

    // Check which sequences contain 'N'/'-' (handled cleanly on CPU so hard-gap semantics match 100%).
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

fn run(cfg: &Config) -> Result<(), String> {
    let simd_level = SimdLevel::from_override(cfg.simd_override);

    // Resolve GPU backend ONLY if requested (`--device gpu` or `--device auto`).
    // In default `--device cpu`, ZERO dlopen calls happen!
    let gpu_backend = match cfg.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(CudaBackend::try_load()?),
        DeviceMode::Auto => CudaBackend::try_load().ok(),
    };

    let raw = fasta::read_input_bytes(&cfg.input)
        .map_err(|e| format!("failed to read input `{}`: {e}", cfg.input))?;
    let arena = fasta::parse_fasta(&raw);
    drop(raw);

    let masks = match cfg.program {
        Program::Segmasker => {
            let params = SegParams::new(cfg.seg_window, cfg.seg_locut, cfg.seg_hicut);
            if let Some(ref backend) = gpu_backend {
                run_seg_gpu(backend, &arena, &params, simd_level, cfg.threads)?
            } else {
                run_seg_cpu(&arena, &params, simd_level, cfg.threads)
            }
        }
        Program::Dustmasker => {
            let params = DustParams::new(cfg.dust_window, cfg.dust_level, cfg.dust_linker);
            if let Some(ref backend) = gpu_backend {
                run_dust_gpu(backend, &arena, params, simd_level, cfg.threads)?
            } else {
                run_dust_cpu(&arena, params, simd_level, cfg.threads)
            }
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

    Ok(())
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
