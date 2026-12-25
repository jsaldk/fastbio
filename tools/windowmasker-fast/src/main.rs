use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

use windowmasker_fast::cli::{self, Config, DeviceMode, Mode};
use windowmasker_fast::counts::{self, select_unit_len, UnitCounts};
use windowmasker_fast::dust::{self, DustParams};
use windowmasker_fast::fasta::{self, FastaArena};
use windowmasker_fast::format;
use windowmasker_fast::gpu::CudaBackend;
use windowmasker_fast::mask::{self, ExtComp, MaskParams, ScoreTable};
use windowmasker_fast::simd::SimdLevel;

fn open_output(path: &str) -> Result<Box<dyn Write>, String> {
    if path == "-" {
        Ok(Box::new(BufWriter::with_capacity(1 << 20, io::stdout())))
    } else {
        let f = File::create(path)
            .map_err(|e| format!("failed to create output file '{path}': {e}"))?;
        Ok(Box::new(BufWriter::with_capacity(1 << 20, f)))
    }
}

fn load_cuda_if_requested(mode: DeviceMode) -> Result<Option<CudaBackend>, String> {
    match mode {
        // CRITICAL: Never invoke dlopen in default `--device cpu` mode!
        DeviceMode::Cpu => Ok(None),
        DeviceMode::Gpu => CudaBackend::try_load()
            .map(Some)
            .map_err(|e| format!("--device gpu requested but no usable CUDA GPU backend: {e}")),
        DeviceMode::Auto => Ok(CudaBackend::try_load().ok()),
    }
}

fn run_mk_counts(cfg: &Config, simd_level: SimdLevel) -> Result<(), String> {
    let cuda = load_cuda_if_requested(cfg.device)?;
    let mut arena = fasta::load_fasta_inputs(&cfg.input, cfg.fa_list)?;
    if cfg.ids.is_some() || cfg.exclude_ids.is_some() {
        let inc = match &cfg.ids {
            Some(p) => Some(fasta::load_id_set(p)?),
            None => None,
        };
        let exc = match &cfg.exclude_ids {
            Some(p) => Some(fasta::load_id_set(p)?),
            None => None,
        };
        arena = fasta::filter_arena_by_ids(arena, inc.as_ref(), exc.as_ref());
    }
    if cfg.checkdup {
        arena = fasta::dedup_arena_by_id(arena);
    }

    let genome_size = cfg
        .genome_size
        .unwrap_or_else(|| arena.total_residues() as u64);
    let unit_len = cfg.unit.unwrap_or_else(|| select_unit_len(genome_size));

    let uc: UnitCounts = if let Some(ref gpu) = cuda {
        match gpu.mk_counts(
            &arena.seqs,
            &arena.seq_offsets,
            &arena.seq_lens,
            unit_len,
            cfg.t_low,
            cfg.t_high,
            cfg.meta.clone(),
        )? {
            Some(res) => res,
            None => counts::mk_counts_cpu(
                &arena,
                unit_len,
                cfg.t_low,
                cfg.t_high,
                cfg.meta.clone(),
                cfg.threads,
                simd_level,
            ),
        }
    } else {
        counts::mk_counts_cpu(
            &arena,
            unit_len,
            cfg.t_low,
            cfg.t_high,
            cfg.meta.clone(),
            cfg.threads,
            simd_level,
        )
    };

    let mut out = open_output(&cfg.output)?;
    counts::write_counts(&mut out, &uc, cfg.sformat)
        .map_err(|e| format!("failed to write counts output: {e}"))?;
    out.flush()
        .map_err(|e| format!("failed to flush counts output: {e}"))?;
    Ok(())
}

fn run_convert(cfg: &Config) -> Result<(), String> {
    let raw = fasta::read_input_bytes(&cfg.input)
        .map_err(|e| format!("failed to read counts input '{}': {e}", cfg.input))?;
    let mut uc = counts::read_counts_bytes(&raw)?;
    if let Some(ref m) = cfg.meta {
        uc.meta = Some(m.clone());
    }
    let mut out = open_output(&cfg.output)?;
    counts::write_counts(&mut out, &uc, cfg.sformat)
        .map_err(|e| format!("failed to write converted counts: {e}"))?;
    out.flush()
        .map_err(|e| format!("failed to flush converted counts: {e}"))?;
    Ok(())
}

fn run_dust_cpu(
    arena: &FastaArena,
    params: DustParams,
    threads: usize,
    simd_level: SimdLevel,
) -> Vec<Vec<(u32, u32)>> {
    let n = arena.len();
    if n == 0 {
        return Vec::new();
    }
    let eff_threads = threads.max(1);
    if eff_threads == 1 || n <= eff_threads * 2 {
        (0..n)
            .map(|i| dust::mask_dna_sequence(arena.seq(i), params, simd_level, eff_threads))
            .collect()
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut results: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        let res_ptr = results.as_mut_ptr() as usize;
        std::thread::scope(|s| {
            for _ in 0..eff_threads.min(n) {
                let nc = &next;
                s.spawn(move || loop {
                    let idx = nc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= n {
                        break;
                    }
                    let ivs = dust::mask_dna_sequence(arena.seq(idx), params, simd_level, 1);
                    unsafe {
                        *((res_ptr as *mut Vec<(u32, u32)>).add(idx)) = ivs;
                    }
                });
            }
        });
        results
    }
}

fn run_ustat(cfg: &Config, simd_level: SimdLevel) -> Result<(), String> {
    let cuda = load_cuda_if_requested(cfg.device)?;
    let ustat_path = cfg
        .ustat
        .as_deref()
        .ok_or_else(|| "missing -ustat counts file".to_string())?;
    let counts_bytes = fasta::read_input_bytes(ustat_path)
        .map_err(|e| format!("failed to read -ustat file '{ustat_path}': {e}"))?;
    let uc = counts::read_counts_bytes(&counts_bytes)?;

    let params = MaskParams::resolve(
        &uc,
        cfg.window,
        cfg.t_low,
        cfg.t_extend,
        cfg.t_thres,
        cfg.t_high,
        cfg.set_t_low,
        cfg.set_t_high,
    )?;

    let mut arena = fasta::load_fasta_inputs(&cfg.input, false)?;
    if cfg.ids.is_some() || cfg.exclude_ids.is_some() {
        let inc = match &cfg.ids {
            Some(p) => Some(fasta::load_id_set(p)?),
            None => None,
        };
        let exc = match &cfg.exclude_ids {
            Some(p) => Some(fasta::load_id_set(p)?),
            None => None,
        };
        arena = fasta::filter_arena_by_ids(arena, inc.as_ref(), exc.as_ref());
    }

    let table = ScoreTable::build(&uc, &params, cfg.threads);

    let mut masks: Vec<Vec<(u32, u32)>> = if let Some(ref gpu) = cuda {
        if let Some(flat) = table.flat_u16_slice() {
            match gpu.mask_batch(
                &arena.seqs,
                &arena.seq_offsets,
                &arena.seq_lens,
                params.unit_len,
                params.win_len,
                params.ext_sum,
                params.thr_sum,
                flat,
            )? {
                Some(raw_comps) => {
                    let n = arena.len();
                    let mut by_seq: Vec<Vec<ExtComp>> = vec![Vec::new(); n];
                    for (sid, comp) in raw_comps {
                        if (sid as usize) < n {
                            by_seq[sid as usize].push(comp);
                        }
                    }
                    let mut out = vec![Vec::new(); n];
                    for i in 0..n {
                        if !by_seq[i].is_empty() {
                            by_seq[i].sort_unstable_by_key(|c| (c.ext_start, c.ext_end));
                            mask::finalize_components(&by_seq[i], &mut out[i]);
                        }
                    }
                    out
                }
                None => mask::mask_arena_cpu(&arena, &table, &params, cfg.threads, simd_level),
            }
        } else {
            mask::mask_arena_cpu(&arena, &table, &params, cfg.threads, simd_level)
        }
    } else {
        mask::mask_arena_cpu(&arena, &table, &params, cfg.threads, simd_level)
    };

    if cfg.dust {
        let dust_params = DustParams::new(64, cfg.dust_level, 1);
        let dust_masks: Vec<Vec<(u32, u32)>> = if let Some(ref gpu) = cuda {
            // Check if any sequence contains N/'-' (hard gaps > 64 handled on CPU for exact parity)
            let mut has_n_seq = vec![false; arena.len()];
            let mut any_clean = false;
            let mut clean_seqs = Vec::new();
            let mut clean_offsets = Vec::new();
            let mut clean_lens = Vec::new();
            let mut clean_map = Vec::new();

            for (i, hn) in has_n_seq.iter_mut().enumerate().take(arena.len()) {
                let seq = arena.seq(i);
                let has_n = seq.iter().any(|&b| b == b'N' || b == b'n' || b == b'-');
                if has_n {
                    *hn = true;
                } else if seq.len() >= 3 {
                    any_clean = true;
                    clean_offsets.push(clean_seqs.len() as u64);
                    clean_seqs.extend_from_slice(seq);
                    clean_lens.push(seq.len() as u32);
                    clean_map.push(i);
                }
            }

            let mut out = vec![Vec::new(); arena.len()];
            if any_clean {
                let raw = gpu.dust_batch(
                    &clean_seqs,
                    &clean_offsets,
                    &clean_lens,
                    dust_params.window,
                    dust_params.level,
                )?;
                for (local_sid, from, to) in raw {
                    let orig_sid = clean_map[local_sid as usize];
                    out[orig_sid].push((from, to));
                }
                for &orig_sid in &clean_map {
                    dust::merge_intervals(&mut out[orig_sid], dust_params.linker as u32);
                }
            }
            for (i, &hn) in has_n_seq.iter().enumerate() {
                if hn {
                    out[i] = dust::mask_dna_sequence(
                        arena.seq(i),
                        dust_params,
                        simd_level,
                        cfg.threads,
                    );
                }
            }
            out
        } else {
            run_dust_cpu(&arena, dust_params, cfg.threads, simd_level)
        };

        for i in 0..masks.len() {
            masks[i] = dust::union_merge_intervals(&masks[i], &dust_masks[i]);
        }
    }

    let mut out = open_output(&cfg.output)?;
    format::write_results(&mut out, &arena, &masks, cfg, simd_level)
        .map_err(|e| format!("failed to write masking output: {e}"))?;
    out.flush()
        .map_err(|e| format!("failed to flush masking output: {e}"))?;
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let cfg = cli::parse_args(&args)?;
    if cfg.print_help {
        print!("{}", cli::help_text());
        return Ok(());
    }
    if cfg.print_version_full {
        print!("{}", cli::version_text(true));
        return Ok(());
    }
    if cfg.print_version {
        print!("{}", cli::version_text(false));
        return Ok(());
    }

    let simd_level = SimdLevel::from_override(cfg.simd_override);
    match cfg.mode {
        Mode::MkCounts => run_mk_counts(&cfg, simd_level),
        Mode::Ustat => run_ustat(&cfg, simd_level),
        Mode::Convert => run_convert(&cfg),
        Mode::None => Err("no operation mode specified".to_string()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("windowmasker-fast error: {msg}");
            ExitCode::FAILURE
        }
    }
}
