mod align;
mod build_index;
mod cli;
mod fastq;
mod index;
mod sam;
mod seed;
mod simd;

use crate::align::{align_pe_slices, align_se_slices, WorkerScratch};
use crate::cli::{
    parse_align_args, parse_build_args, print_align_help, AlignConfig, Command, InputFormat,
};
use crate::fastq::{FastqBlockReader, FastqSliceIter, ReadRecord, SeqReader};
use crate::index::Bt2Index;
use crate::sam::{format_pe_sam, format_se_sam, write_sam_header, AlignStats};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Condvar, Mutex};
use std::thread;

enum WorkItem {
    SeRaw {
        chunk_id: usize,
        start_read_id: u64,
        raw: Vec<u8>,
        max_take: usize,
    },
    PeRaw {
        chunk_id: usize,
        start_pair_id: u64,
        raw1: Vec<u8>,
        raw2: Vec<u8>,
        max_take: usize,
    },
    SeRecs {
        chunk_id: usize,
        recs: Vec<ReadRecord>,
    },
    PeRecs {
        chunk_id: usize,
        pairs: Vec<(ReadRecord, ReadRecord)>,
    },
}

struct WorkQueue {
    items: VecDeque<WorkItem>,
    closed: bool,
}

struct OutQueue {
    ready: BTreeMap<usize, (Vec<u8>, AlignStats)>,
    free_bufs: Vec<Vec<u8>>,
    done: bool,
}

fn can_use_raw_fastq(cfg: &AlignConfig) -> bool {
    cfg.input_format == InputFormat::Fastq
        && cfg.phred_offset == 33
        && cfg.trim5 == 0
        && cfg.trim3 == 0
        && cfg.skip == 0
        && cfg.interleaved.is_empty()
}

fn process_work_item(
    item: WorkItem,
    idx: &Bt2Index,
    cfg: &AlignConfig,
    sc: &mut WorkerScratch,
    mut buf: Vec<u8>,
) -> (usize, Vec<u8>, AlignStats) {
    buf.clear();
    match item {
        WorkItem::SeRaw {
            chunk_id,
            start_read_id,
            raw,
            max_take,
        } => {
            buf.reserve((raw.len() * 5) / 4 + 4096);
            let mut st = AlignStats::default();
            let mut rid = start_read_id;
            for (count, (name, seq, qual)) in FastqSliceIter::new(&raw).enumerate() {
                if count >= max_take {
                    break;
                }
                let res = align_se_slices(idx, cfg, rid, seq, qual, sc);
                format_se_sam(&mut buf, idx, cfg, name, seq, qual, &res, &mut st);
                rid += 1;
            }
            (chunk_id, buf, st)
        }
        WorkItem::PeRaw {
            chunk_id,
            start_pair_id,
            raw1,
            raw2,
            max_take,
        } => {
            buf.reserve(((raw1.len() + raw2.len()) * 5) / 4 + 4096);
            let mut st = AlignStats {
                is_paired: true,
                ..Default::default()
            };
            let mut pid = start_pair_id;
            let mut count = 0usize;
            let mut it1 = FastqSliceIter::new(&raw1);
            let mut it2 = FastqSliceIter::new(&raw2);
            while count < max_take {
                let (Some((n1, s1, q1)), Some((n2, s2, q2))) = (it1.next(), it2.next()) else {
                    break;
                };
                let res = align_pe_slices(idx, cfg, pid, s1, q1, s2, q2, sc);
                format_pe_sam(&mut buf, idx, cfg, n1, s1, q1, n2, s2, q2, &res, &mut st);
                pid += 1;
                count += 1;
            }
            (chunk_id, buf, st)
        }
        WorkItem::SeRecs { chunk_id, recs } => {
            buf.reserve(recs.len() * 320);
            let mut st = AlignStats::default();
            for rec in &recs {
                let res = align_se_slices(idx, cfg, rec.id, &rec.seq, &rec.qual, sc);
                format_se_sam(&mut buf, idx, cfg, &rec.name, &rec.seq, &rec.qual, &res, &mut st);
            }
            (chunk_id, buf, st)
        }
        WorkItem::PeRecs { chunk_id, pairs } => {
            buf.reserve(pairs.len() * 640);
            let mut st = AlignStats {
                is_paired: true,
                ..Default::default()
            };
            for (r1, r2) in &pairs {
                let res = align_pe_slices(idx, cfg, r1.id, &r1.seq, &r1.qual, &r2.seq, &r2.qual, sc);
                format_pe_sam(
                    &mut buf, idx, cfg, &r1.name, &r1.seq, &r1.qual, &r2.name, &r2.seq, &r2.qual,
                    &res, &mut st,
                );
            }
            (chunk_id, buf, st)
        }
    }
}

fn run_align(cfg: &AlignConfig) -> Result<(), String> {
    let need_rev = cfg.seed_mm > 0;
    let idx = Bt2Index::load(&cfg.index_prefix, need_rev)?;

    let mut out_writer: BufWriter<Box<dyn Write + Send>> = match &cfg.output_sam {
        Some(path) => {
            let f = File::create(path)
                .map_err(|e| format!("cannot create output SAM {}: {e}", path.display()))?;
            BufWriter::with_capacity(2 << 20, Box::new(f))
        }
        None => BufWriter::with_capacity(2 << 20, Box::new(std::io::stdout())),
    };

    write_sam_header(&mut out_writer, &idx, cfg)?;

    let is_pe = !cfg.mates1.is_empty() || !cfg.interleaved.is_empty();
    let n_threads = cfg.threads.max(1);
    let raw_fast = can_use_raw_fastq(cfg);

    // Fast single-thread direct path (zero sync overhead, zero per-read heap allocs!)
    if n_threads == 1 && raw_fast {
        let mut sc = WorkerScratch::new(cfg);
        let mut total_stats = AlignStats {
            is_paired: is_pe,
            ..Default::default()
        };
        let mut reusable_buf = Vec::with_capacity(1 << 20);
        if !is_pe {
            let mut br = FastqBlockReader::new(cfg.unpaired.clone())?;
            let mut read_id = 0u64;
            let mut processed = 0usize;
            while let Some((raw, nrecs)) = br.next_block(2048)? {
                let take = cfg
                    .upto
                    .map(|u| u.saturating_sub(processed).min(nrecs))
                    .unwrap_or(nrecs);
                if take == 0 {
                    break;
                }
                reusable_buf.clear();
                let mut st = AlignStats::default();
                let mut rid = read_id;
                for (count, (name, seq, qual)) in FastqSliceIter::new(&raw).enumerate() {
                    if count >= take {
                        break;
                    }
                    let res = align_se_slices(&idx, cfg, rid, seq, qual, &mut sc);
                    format_se_sam(&mut reusable_buf, &idx, cfg, name, seq, qual, &res, &mut st);
                    rid += 1;
                }
                total_stats.merge(&st);
                out_writer
                    .write_all(&reusable_buf)
                    .map_err(|e| format!("SAM write error: {e}"))?;
                read_id += take as u64;
                processed += take;
                if let Some(u) = cfg.upto {
                    if processed >= u {
                        break;
                    }
                }
            }
        } else {
            let mut br1 = FastqBlockReader::new(cfg.mates1.clone())?;
            let mut br2 = FastqBlockReader::new(cfg.mates2.clone())?;
            let mut pair_id = 0u64;
            let mut processed = 0usize;
            while let Some((raw1, n1)) = br1.next_block(1024)? {
                let Some((raw2, n2)) = br2.next_block(n1)? else {
                    break;
                };
                let n = n1.min(n2);
                let take = cfg
                    .upto
                    .map(|u| u.saturating_sub(processed).min(n))
                    .unwrap_or(n);
                if take == 0 {
                    break;
                }
                reusable_buf.clear();
                let mut st = AlignStats {
                    is_paired: true,
                    ..Default::default()
                };
                let mut pid = pair_id;
                let mut count = 0usize;
                let mut it1 = FastqSliceIter::new(&raw1);
                let mut it2 = FastqSliceIter::new(&raw2);
                while count < take {
                    let (Some((n1, s1, q1)), Some((n2, s2, q2))) = (it1.next(), it2.next()) else {
                        break;
                    };
                    let res = align_pe_slices(&idx, cfg, pid, s1, q1, s2, q2, &mut sc);
                    format_pe_sam(&mut reusable_buf, &idx, cfg, n1, s1, q1, n2, s2, q2, &res, &mut st);
                    pid += 1;
                    count += 1;
                }
                total_stats.merge(&st);
                out_writer
                    .write_all(&reusable_buf)
                    .map_err(|e| format!("SAM write error: {e}"))?;
                pair_id += take as u64;
                processed += take;
                if let Some(u) = cfg.upto {
                    if processed >= u {
                        break;
                    }
                }
            }
        }
        out_writer
            .flush()
            .map_err(|e| format!("SAM flush error: {e}"))?;
        if !cfg.quiet {
            total_stats.print_summary();
        }
        return Ok(());
    }

    // Persistent multi-threaded pipeline:
    // Reader (main thread) -> bounded WorkQueue -> N persistent workers -> ordered OutQueue -> dedicated Writer thread
    let in_q = (
        Mutex::new(WorkQueue {
            items: VecDeque::new(),
            closed: false,
        }),
        Condvar::new(),
        Condvar::new(),
    );
    let max_in_flight = (n_threads * 2).max(4);
    let out_q = (
        Mutex::new(OutQueue {
            ready: BTreeMap::new(),
            free_bufs: Vec::with_capacity(max_in_flight),
            done: false,
        }),
        Condvar::new(),
    );

    let idx_ref = &idx;
    let in_q_ref = &in_q;
    let out_q_ref = &out_q;

    let writer_res: Result<AlignStats, String> = thread::scope(|s| {
        // Dedicated ordered SAM writer thread (overlaps 100% of disk write with worker CPU!)
        let writer_handle = s.spawn(move || -> Result<AlignStats, String> {
            let mut next_chunk = 0usize;
            let mut stats = AlignStats {
                is_paired: is_pe,
                ..Default::default()
            };
            loop {
                let item = {
                    let mut g = out_q_ref.0.lock().unwrap();
                    loop {
                        if let Some(v) = g.ready.remove(&next_chunk) {
                            break Some(v);
                        }
                        if g.done && g.ready.is_empty() {
                            break None;
                        }
                        g = out_q_ref.1.wait(g).unwrap();
                    }
                };
                match item {
                    Some((buf, st)) => {
                        stats.merge(&st);
                        out_writer
                            .write_all(&buf)
                            .map_err(|e| format!("SAM write error: {e}"))?;
                        let mut og = out_q_ref.0.lock().unwrap();
                        if og.free_bufs.len() < max_in_flight {
                            og.free_bufs.push(buf);
                        }
                        next_chunk += 1;
                    }
                    None => break,
                }
            }
            out_writer
                .flush()
                .map_err(|e| format!("SAM flush error: {e}"))?;
            Ok(stats)
        });

        // Spawn N persistent worker threads (ZERO per-batch spawn/join overhead!)
        let mut workers = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            workers.push(s.spawn(move || {
                let mut sc = WorkerScratch::new(cfg);
                loop {
                    let job = {
                        let mut g = in_q_ref.0.lock().unwrap();
                        loop {
                            if let Some(it) = g.items.pop_front() {
                                in_q_ref.2.notify_one();
                                break Some(it);
                            }
                            if g.closed {
                                break None;
                            }
                            g = in_q_ref.1.wait(g).unwrap();
                        }
                    };
                    let Some(item) = job else {
                        break;
                    };
                    let buf = out_q_ref
                        .0
                        .lock()
                        .unwrap()
                        .free_bufs
                        .pop()
                        .unwrap_or_default();
                    let (chunk_id, buf, st) = process_work_item(item, idx_ref, cfg, &mut sc, buf);
                    let mut og = out_q_ref.0.lock().unwrap();
                    og.ready.insert(chunk_id, (buf, st));
                    out_q_ref.1.notify_one();
                }
            }));
        }

        // Producer (reader) pushes chunks into WorkQueue
        let push_job = |item: WorkItem| {
            let mut g = in_q_ref.0.lock().unwrap();
            while g.items.len() >= max_in_flight {
                g = in_q_ref.2.wait(g).unwrap();
            }
            g.items.push_back(item);
            in_q_ref.1.notify_one();
        };

        let producer_res: Result<(), String> = (|| {
            let mut chunk_id = 0usize;
            if raw_fast && !is_pe {
                let mut br = FastqBlockReader::new(cfg.unpaired.clone())?;
                let mut read_id = 0u64;
                let mut processed = 0usize;
                let block_recs = 1024usize;
                while let Some((raw, nrecs)) = br.next_block(block_recs)? {
                    let take = cfg
                        .upto
                        .map(|u| u.saturating_sub(processed).min(nrecs))
                        .unwrap_or(nrecs);
                    if take == 0 {
                        break;
                    }
                    push_job(WorkItem::SeRaw {
                        chunk_id,
                        start_read_id: read_id,
                        raw,
                        max_take: take,
                    });
                    chunk_id += 1;
                    read_id += take as u64;
                    processed += take;
                    if let Some(u) = cfg.upto {
                        if processed >= u {
                            break;
                        }
                    }
                }
            } else if raw_fast && is_pe {
                let mut br1 = FastqBlockReader::new(cfg.mates1.clone())?;
                let mut br2 = FastqBlockReader::new(cfg.mates2.clone())?;
                let mut pair_id = 0u64;
                let mut processed = 0usize;
                let block_pairs = 512usize;
                while let Some((raw1, n1)) = br1.next_block(block_pairs)? {
                    let Some((raw2, n2)) = br2.next_block(n1)? else {
                        break;
                    };
                    let n = n1.min(n2);
                    let take = cfg
                        .upto
                        .map(|u| u.saturating_sub(processed).min(n))
                        .unwrap_or(n);
                    if take == 0 {
                        break;
                    }
                    push_job(WorkItem::PeRaw {
                        chunk_id,
                        start_pair_id: pair_id,
                        raw1,
                        raw2,
                        max_take: take,
                    });
                    chunk_id += 1;
                    pair_id += take as u64;
                    processed += take;
                    if let Some(u) = cfg.upto {
                        if processed >= u {
                            break;
                        }
                    }
                }
            } else if !is_pe {
                let mut reader = SeqReader::new(
                    cfg.unpaired.clone(),
                    cfg.input_format,
                    cfg.phred_offset,
                    cfg.trim5,
                    cfg.trim3,
                )?;
                for _ in 0..cfg.skip {
                    if reader.next_record()?.is_none() {
                        break;
                    }
                }
                let mut processed = 0usize;
                loop {
                    let want = cfg
                        .upto
                        .map(|u| u.saturating_sub(processed).min(1024))
                        .unwrap_or(1024);
                    if want == 0 {
                        break;
                    }
                    let recs = reader.read_batch(want)?;
                    if recs.is_empty() {
                        break;
                    }
                    processed += recs.len();
                    push_job(WorkItem::SeRecs { chunk_id, recs });
                    chunk_id += 1;
                }
            } else {
                let mut r1 = if !cfg.interleaved.is_empty() {
                    SeqReader::new(
                        cfg.interleaved.clone(),
                        cfg.input_format,
                        cfg.phred_offset,
                        cfg.trim5,
                        cfg.trim3,
                    )?
                } else {
                    SeqReader::new(
                        cfg.mates1.clone(),
                        cfg.input_format,
                        cfg.phred_offset,
                        cfg.trim5,
                        cfg.trim3,
                    )?
                };
                let mut r2 = if !cfg.interleaved.is_empty() {
                    None
                } else {
                    Some(SeqReader::new(
                        cfg.mates2.clone(),
                        cfg.input_format,
                        cfg.phred_offset,
                        cfg.trim5,
                        cfg.trim3,
                    )?)
                };
                for _ in 0..cfg.skip {
                    let a = r1.next_record()?;
                    let b = match r2.as_mut() {
                        Some(rr) => rr.next_record()?,
                        None => r1.next_record()?,
                    };
                    if a.is_none() || b.is_none() {
                        break;
                    }
                }
                let mut processed = 0usize;
                loop {
                    let want = cfg
                        .upto
                        .map(|u| u.saturating_sub(processed).min(512))
                        .unwrap_or(512);
                    if want == 0 {
                        break;
                    }
                    let mut pairs = Vec::with_capacity(want);
                    while pairs.len() < want {
                        let a = r1.next_record()?;
                        let b = match r2.as_mut() {
                            Some(rr) => rr.next_record()?,
                            None => r1.next_record()?,
                        };
                        match (a, b) {
                            (Some(x), Some(y)) => pairs.push((x, y)),
                            _ => break,
                        }
                    }
                    if pairs.is_empty() {
                        break;
                    }
                    processed += pairs.len();
                    push_job(WorkItem::PeRecs { chunk_id, pairs });
                    chunk_id += 1;
                }
            }
            Ok(())
        })();

        // Close input queue and wait for all workers to finish
        {
            let mut g = in_q_ref.0.lock().unwrap();
            g.closed = true;
            in_q_ref.1.notify_all();
        }
        for w in workers {
            w.join().unwrap();
        }
        // Signal writer thread that all chunks have been produced
        {
            let mut og = out_q_ref.0.lock().unwrap();
            og.done = true;
            out_q_ref.1.notify_all();
        }
        let w_out = writer_handle.join().unwrap();
        producer_res?;
        w_out
    });

    let total_stats = writer_res?;
    if !cfg.quiet {
        total_stats.print_summary();
    }
    Ok(())
}

fn main() {
    let raw_args: Vec<String> = std::env::args().collect();
    let prog = raw_args
        .first()
        .map(|s| s.rsplit('/').next().unwrap_or(s.as_str()))
        .unwrap_or("bowtie2-fast");
    let full_cmdline = raw_args.join(" ");

    let (is_build, sub_args): (bool, &[String]) = if prog.contains("bowtie2-build") {
        (true, &raw_args[1..])
    } else if raw_args.len() >= 2 && raw_args[1] == "build" {
        (true, &raw_args[2..])
    } else if raw_args.len() >= 2 && raw_args[1] == "align" {
        (false, &raw_args[2..])
    } else {
        (false, &raw_args[1..])
    };

    let cmd = if is_build {
        parse_build_args(sub_args)
    } else {
        parse_align_args(sub_args, full_cmdline)
    };

    let cmd = match cmd {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };

    let res = match cmd {
        Command::Version => {
            println!(
                "bowtie2-fast 0.3.0 (Bowtie 2 version 2.4.2 compatible, SIMD: {})",
                simd::simd_level_name()
            );
            Ok(())
        }
        Command::Info => {
            println!("bowtie2-fast 0.3.0");
            println!("simd_level: {}", simd::simd_level_name());
            println!("compatible_upstream: Bowtie 2 v2.4.2");
            Ok(())
        }
        Command::Help => {
            print_align_help();
            Ok(())
        }
        Command::Build(bcfg) => build_index::run_build(&bcfg),
        Command::Align(acfg) => run_align(&acfg),
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::simd::*;

    #[test]
    fn test_simd_vs_scalar_parity() {
        let mut seed = 0x123456789ABCDEFu64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        for trial in 0..100 {
            let rlen = 60 + (next_u64() as usize % 120);
            let dpad = 15usize;
            let band_w = 2 * dpad + 1;
            let ref_len = rlen + band_w - 1;
            let mut ref_win = vec![0u8; ref_len];
            for b in &mut ref_win {
                let v = (next_u64() % 20) as u8;
                *b = if v == 19 { 4 } else { v % 4 };
            }
            let mut read = Vec::with_capacity(rlen);
            let mut qpen = Vec::with_capacity(rlen);
            let mode = trial % 4;
            for i in 0..rlen {
                let r_idx = match mode {
                    0 => i + dpad,
                    1 => {
                        if i < rlen / 2 {
                            i + dpad
                        } else {
                            i + dpad + 3
                        }
                    }
                    2 => {
                        if i < rlen / 2 {
                            i + dpad
                        } else {
                            i + dpad - 3
                        }
                    }
                    _ => i + dpad,
                };
                let mut b = ref_win[r_idx.min(ref_len - 1)];
                if (next_u64() % 15) == 0 {
                    b = (b + 1) % 4;
                }
                if mode == 3 && (i < 15 || i >= rlen - 15) {
                    b = (b + 2) % 4;
                }
                read.push(b);
                qpen.push((2 + (next_u64() % 5)) as u8);
            }

            let mut mm_s = 0;
            let mut n_s = 0;
            let mut mm_v = 0;
            let mut n_v = 0;
            let sc_s = unsafe {
                bt2_ungapped_score_scalar(
                    read.as_ptr(),
                    qpen.as_ptr(),
                    ref_win[dpad..].as_ptr(),
                    rlen as i32,
                    0,
                    1,
                    -10000,
                    &mut mm_s,
                    &mut n_s,
                )
            };
            let sc_v = unsafe {
                bt2_ungapped_score(
                    read.as_ptr(),
                    qpen.as_ptr(),
                    ref_win[dpad..].as_ptr(),
                    rlen as i32,
                    0,
                    1,
                    -10000,
                    &mut mm_v,
                    &mut n_v,
                )
            };
            assert_eq!(sc_s, sc_v, "ungapped score mismatch on trial {trial}");
            assert_eq!(mm_s, mm_v, "ungapped mm mismatch on trial {trial}");
            assert_eq!(n_s, n_v, "ungapped n mismatch on trial {trial}");

            let sc_se = unsafe {
                bt2_ungapped_score_scalar(
                    read.as_ptr(),
                    qpen.as_ptr(),
                    ref_win[dpad..].as_ptr(),
                    rlen as i32,
                    0,
                    1,
                    -50,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            let sc_ve = unsafe {
                bt2_ungapped_score(
                    read.as_ptr(),
                    qpen.as_ptr(),
                    ref_win[dpad..].as_ptr(),
                    rlen as i32,
                    0,
                    1,
                    -50,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(sc_se < -50, sc_ve < -50, "early-exit threshold mismatch trial {trial}");
            if sc_se >= -50 {
                assert_eq!(sc_se, sc_ve);
            }

            for &is_local in &[0i32, 1i32] {
                let ma = if is_local == 1 { 2 } else { 0 };
                let res_s = unsafe {
                    bt2_banded_dp32_scalar(
                        read.as_ptr(),
                        qpen.as_ptr(),
                        rlen as i32,
                        ref_win.as_ptr(),
                        ref_len as i32,
                        band_w as i32,
                        0,
                        (band_w - 1) as i32,
                        ma,
                        1,
                        5,
                        3,
                        5,
                        3,
                        4,
                        is_local,
                        std::ptr::null_mut(),
                    )
                };
                let res_v = unsafe {
                    bt2_banded_dp32(
                        read.as_ptr(),
                        qpen.as_ptr(),
                        rlen as i32,
                        ref_win.as_ptr(),
                        ref_len as i32,
                        band_w as i32,
                        0,
                        (band_w - 1) as i32,
                        ma,
                        1,
                        5,
                        3,
                        5,
                        3,
                        4,
                        is_local,
                        std::ptr::null_mut(),
                    )
                };
                assert_eq!(
                    res_s, res_v,
                    "score-only DP mismatch trial {trial} local={is_local}"
                );

                let mut tb_s = vec![0u8; rlen * BT2_BAND_LANES];
                let mut tb_v = vec![0u8; rlen * BT2_BAND_LANES];
                let res_st = unsafe {
                    bt2_banded_dp32_scalar(
                        read.as_ptr(),
                        qpen.as_ptr(),
                        rlen as i32,
                        ref_win.as_ptr(),
                        ref_len as i32,
                        band_w as i32,
                        0,
                        (band_w - 1) as i32,
                        ma,
                        1,
                        5,
                        3,
                        5,
                        3,
                        4,
                        is_local,
                        tb_s.as_mut_ptr(),
                    )
                };
                let res_vt = unsafe {
                    bt2_banded_dp32(
                        read.as_ptr(),
                        qpen.as_ptr(),
                        rlen as i32,
                        ref_win.as_ptr(),
                        ref_len as i32,
                        band_w as i32,
                        0,
                        (band_w - 1) as i32,
                        ma,
                        1,
                        5,
                        3,
                        5,
                        3,
                        4,
                        is_local,
                        tb_v.as_mut_ptr(),
                    )
                };
                assert_eq!(res_st, res_vt, "traced DP result mismatch trial {trial}");
                assert_eq!(res_s, res_vt, "score-only vs traced mismatch trial {trial}");
                assert_eq!(tb_s, tb_v, "traceback matrix mismatch trial {trial}");
            }
        }
    }
}
