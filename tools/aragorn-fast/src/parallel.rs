use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::fasta::SequenceReader;
use crate::output::{write_contig_output, write_footer, write_header};
use crate::overlap::{insert_gene_slot, remove_overlapping_trna};
use crate::scanner::{scan_window_strand, ScanScratch, WindowCandidate};
use crate::simd;
use crate::types::{
    Config, Gene, RunTotals, SequenceRecord, BASE_NOBASE, LSEQ, SIMD_PAD,
};

const BATCH_MAX_BASES: usize = 32 * 1024 * 1024;
const BATCH_MAX_CONTIGS: usize = 4096;

#[derive(Clone, Copy)]
struct WindowSpec {
    contig_idx: usize,
    win_start_idx: usize,
    win_len: usize,
    coord_start: i64,
    loffset: usize,
    roffset: usize,
}

struct PreparedContig {
    rec: SequenceRecord,
    padded: Vec<u8>,
    window_offset: usize,
    window_count: usize,
}

fn prepare_contig(rec: SequenceRecord, contig_idx: usize, cfg: &Config, specs: &mut Vec<WindowSpec>) -> PreparedContig {
    let psmax = rec.bases.len();
    let rewind = cfg.rewind_size();
    let drewind = 2 * rewind;
    let step = LSEQ.saturating_sub(drewind).max(1);
    let window_offset = specs.len();

    let padded = if cfg.linear {
        let total = psmax + drewind;
        let mut p = Vec::with_capacity(total + SIMD_PAD);
        p.resize(rewind, BASE_NOBASE);
        p.extend_from_slice(&rec.bases);
        p.resize(total, BASE_NOBASE);
        p.resize(total + SIMD_PAD, BASE_NOBASE);

        let mut off = 0usize;
        loop {
            let reach_end = off + LSEQ >= psmax + rewind;
            let end = if reach_end { total } else { off + LSEQ };
            let win_len = end - off;
            let coord_start = (off as i64) - (rewind as i64) + 1;
            specs.push(WindowSpec {
                contig_idx,
                win_start_idx: off,
                win_len,
                coord_start,
                loffset: rewind,
                roffset: rewind,
            });
            if reach_end {
                break;
            }
            off += step;
        }
        p
    } else if psmax <= drewind {
        let gap = drewind - psmax;
        let mut wseq = Vec::with_capacity(drewind);
        wseq.extend_from_slice(&rec.bases);
        wseq.resize(drewind, BASE_NOBASE);

        let total = gap + psmax + psmax + drewind;
        let mut p = Vec::with_capacity(total + SIMD_PAD);
        p.resize(gap, BASE_NOBASE);
        p.extend_from_slice(&rec.bases);
        p.extend_from_slice(&rec.bases);
        p.extend_from_slice(&wseq);
        p.resize(total + SIMD_PAD, BASE_NOBASE);

        specs.push(WindowSpec {
            contig_idx,
            win_start_idx: 0,
            win_len: total,
            coord_start: 1 - (drewind as i64),
            loffset: drewind,
            roffset: drewind,
        });
        p
    } else {
        let total = psmax + drewind;
        let mut p = Vec::with_capacity(total + SIMD_PAD);
        p.extend_from_slice(&rec.bases);
        p.extend_from_slice(&rec.bases[..drewind]);
        p.resize(total + SIMD_PAD, BASE_NOBASE);

        let mut off = 0usize;
        loop {
            let reach_end = off + LSEQ >= psmax;
            let end = if reach_end { total } else { off + LSEQ };
            let win_len = end - off;
            let coord_start = (off as i64) + 1;
            specs.push(WindowSpec {
                contig_idx,
                win_start_idx: off,
                win_len,
                coord_start,
                loffset: rewind,
                roffset: rewind,
            });
            if reach_end {
                break;
            }
            off += step;
        }
        p
    };

    let window_count = specs.len() - window_offset;
    PreparedContig {
        rec,
        padded,
        window_offset,
        window_count,
    }
}

fn process_window(
    spec: &WindowSpec,
    padded: &[u8],
    cfg: &Config,
    scratch: &mut ScanScratch,
    fwd_buf: &mut Vec<u8>,
    rev_buf: &mut Vec<u8>,
) -> Vec<WindowCandidate> {
    let mut out = Vec::new();
    let len = spec.win_len;
    let src = &padded[spec.win_start_idx..spec.win_start_idx + len];

    fwd_buf.clear();
    fwd_buf.extend_from_slice(src);
    fwd_buf.resize(len + SIMD_PAD, BASE_NOBASE);

    if cfg.both != 1 {
        scan_window_strand(
            fwd_buf,
            len,
            spec.loffset,
            spec.roffset,
            spec.coord_start,
            false,
            cfg,
            scratch,
            &mut out,
        );
    }

    if cfg.both > 0 {
        rev_buf.resize(len + SIMD_PAD, BASE_NOBASE);
        simd::revcomp(&fwd_buf[..len], &mut rev_buf[..len]);
        for b in &mut rev_buf[len..len + SIMD_PAD] {
            *b = BASE_NOBASE;
        }
        scan_window_strand(
            rev_buf,
            len,
            spec.loffset,
            spec.roffset,
            spec.coord_start + len as i64,
            true,
            cfg,
            scratch,
            &mut out,
        );
    }

    out
}

pub fn run_pipeline<W: Write>(
    reader: &mut SequenceReader,
    writer: W,
    cfg: &Config,
) -> io::Result<()> {
    let mut out = BufWriter::with_capacity(256 * 1024, writer);
    write_header(&mut out, cfg)?;

    let mut totals = RunTotals::default();
    let num_threads = cfg.threads.max(1);

    loop {
        // Read a bounded batch of contigs synchronously so any I/O or gzip error
        // propagates immediately with zero dangling worker threads or deadlocks.
        let mut batch: Vec<PreparedContig> = Vec::new();
        let mut specs: Vec<WindowSpec> = Vec::new();
        let mut batch_bases = 0usize;

        while batch.len() < BATCH_MAX_CONTIGS && (batch.is_empty() || batch_bases < BATCH_MAX_BASES)
        {
            match reader.next_record()? {
                Some(rec) => {
                    batch_bases += rec.bases.len();
                    let cidx = batch.len();
                    let prepared = prepare_contig(rec, cidx, cfg, &mut specs);
                    batch.push(prepared);
                }
                None => break,
            }
        }

        if batch.is_empty() {
            break;
        }

        let total_windows = specs.len();
        let mut results: Vec<Vec<WindowCandidate>> = vec![Vec::new(); total_windows];

        if num_threads == 1 || total_windows <= 1 {
            let mut scratch = ScanScratch::new();
            let mut fwd_buf = Vec::with_capacity(LSEQ + 4096 + SIMD_PAD);
            let mut rev_buf = Vec::with_capacity(LSEQ + 4096 + SIMD_PAD);
            for (widx, spec) in specs.iter().enumerate() {
                results[widx] = process_window(
                    spec,
                    &batch[spec.contig_idx].padded,
                    cfg,
                    &mut scratch,
                    &mut fwd_buf,
                    &mut rev_buf,
                );
            }
        } else {
            let workers = num_threads.min(total_windows);
            let next_idx = AtomicUsize::new(0);
            let specs_ref = &specs;
            let batch_ref = &batch;
            let results_ptr = results.as_mut_ptr() as usize;

            // Each index in `0..total_windows` is claimed at most once via `fetch_add(1)`,
            // guaranteeing disjoint mutable access to `results[widx]`.
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| {
                        let mut scratch = ScanScratch::new();
                        let mut fwd_buf = Vec::with_capacity(LSEQ + 4096 + SIMD_PAD);
                        let mut rev_buf = Vec::with_capacity(LSEQ + 4096 + SIMD_PAD);
                        loop {
                            let widx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if widx >= total_windows {
                                break;
                            }
                            let spec = &specs_ref[widx];
                            let cands = process_window(
                                spec,
                                &batch_ref[spec.contig_idx].padded,
                                cfg,
                                &mut scratch,
                                &mut fwd_buf,
                                &mut rev_buf,
                            );
                            unsafe {
                                let slot = (results_ptr as *mut Vec<WindowCandidate>).add(widx);
                                *slot = cands;
                            }
                        }
                    });
                }
            });
        }

        // Deterministic ordered merge & output per contig
        for contig in &batch {
            let psmax = contig.rec.bases.len() as i64;
            let mut genes: Vec<Gene> = Vec::new();
            let w0 = contig.window_offset;
            let w1 = w0 + contig.window_count;
            for widx in w0..w1 {
                for cand in results[widx].drain(..) {
                    insert_gene_slot(
                        &contig.rec.name,
                        psmax,
                        &mut genes,
                        cand.gene,
                        cand.window_start,
                        cand.comp,
                        cfg,
                    );
                }
            }
            if cfg.maxintronlen > 0 {
                remove_overlapping_trna(psmax, &mut genes, cfg);
            }
            write_contig_output(&mut out, &contig.rec, &mut genes, cfg, &mut totals)?;
        }
    }

    write_footer(&mut out, cfg, &totals)?;
    out.flush()?;
    Ok(())
}
