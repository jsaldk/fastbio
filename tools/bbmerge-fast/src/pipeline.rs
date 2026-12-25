use crate::cli::Config;
use crate::fastq::{is_gzip_path, FastqBatch, PairReader, DEFAULT_BATCH_RECORDS};
use crate::merge::{process_batch, BatchOutput, MergeScratch};
use crate::stats::MergeStats;
use flate2::write::GzEncoder;
use flate2::{Compress, Compression, Crc, FlushCompress, Status};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

/// Bounded MPMC queue with unconditional close/abort wakeup so no thread can ever deadlock.
struct BoundedQueue<T> {
    state: Mutex<QueueState<T>>,
    not_empty: Condvar,
    not_full: Condvar,
    cap: usize,
}

struct QueueState<T> {
    buf: VecDeque<T>,
    closed: bool,
    aborted: bool,
}

impl<T> BoundedQueue<T> {
    fn new(cap: usize) -> Self {
        Self {
            state: Mutex::new(QueueState {
                buf: VecDeque::with_capacity(cap),
                closed: false,
                aborted: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            cap: cap.max(1),
        }
    }

    fn push(&self, item: T) -> Result<(), T> {
        let mut st = self.state.lock().unwrap();
        while st.buf.len() >= self.cap && !st.closed && !st.aborted {
            st = self.not_full.wait(st).unwrap();
        }
        if st.closed || st.aborted {
            return Err(item);
        }
        st.buf.push_back(item);
        self.not_empty.notify_one();
        Ok(())
    }

    fn pop(&self) -> Option<T> {
        let mut st = self.state.lock().unwrap();
        while st.buf.is_empty() && !st.closed && !st.aborted {
            st = self.not_empty.wait(st).unwrap();
        }
        if st.aborted {
            return None;
        }
        let item = st.buf.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    fn try_pop(&self) -> Option<T> {
        let mut st = self.state.lock().unwrap();
        if st.aborted {
            return None;
        }
        let item = st.buf.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    fn try_push(&self, item: T) {
        let mut st = self.state.lock().unwrap();
        if !st.closed && !st.aborted && st.buf.len() < self.cap {
            st.buf.push_back(item);
            self.not_empty.notify_one();
        }
    }

    fn close(&self) {
        let mut st = self.state.lock().unwrap();
        st.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    fn abort(&self) {
        let mut st = self.state.lock().unwrap();
        st.closed = true;
        st.aborted = true;
        st.buf.clear();
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

struct WorkItem {
    seq_id: u64,
    batch: FastqBatch,
}

struct DoneItem {
    seq_id: u64,
    merged: Vec<u8>,
    unmerged1: Vec<u8>,
    unmerged2: Vec<u8>,
    stats: MergeStats,
}

struct DoneBuffers {
    merged: Vec<u8>,
    unmerged1: Vec<u8>,
    unmerged2: Vec<u8>,
}

/// Reusable single-member RFC 1952 gzip compressor that avoids allocating a fresh
/// ~260 KiB zlib deflate state per batch.
struct ReusableGzCompressor {
    compress: Compress,
    crc: Crc,
    xfl: u8,
}

impl ReusableGzCompressor {
    fn new(level: u32) -> Self {
        let comp = Compression::new(level);
        let xfl = if level >= 9 {
            2
        } else if level <= 1 {
            4
        } else {
            0
        };
        Self {
            compress: Compress::new(comp, false),
            crc: Crc::new(),
            xfl,
        }
    }

    fn compress_into(&mut self, raw: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
        out.clear();
        if raw.is_empty() {
            return Ok(());
        }
        out.reserve(raw.len() / 2 + 64);
        // RFC 1952 header matching flate2::GzEncoder defaults (mtime=0, os=255)
        out.extend_from_slice(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, self.xfl, 255]);

        self.compress.reset();
        self.crc.reset();
        self.crc.update(raw);

        let mut in_pos = 0usize;
        loop {
            if out.capacity() - out.len() < 16384 {
                out.reserve((raw.len() - in_pos).max(16384));
            }
            let before_in = self.compress.total_in();
            let status = self
                .compress
                .compress_vec(&raw[in_pos..], out, FlushCompress::Finish)
                .map_err(|e| format!("gzip compress error: {e}"))?;
            let consumed = (self.compress.total_in() - before_in) as usize;
            in_pos += consumed;
            match status {
                Status::StreamEnd => break,
                Status::Ok | Status::BufError => continue,
            }
        }

        out.extend_from_slice(&self.crc.sum().to_le_bytes());
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        Ok(())
    }
}

fn open_output_writer(path: Option<&Path>) -> Result<Option<(BufWriter<File>, bool)>, String> {
    match path {
        None => Ok(None),
        Some(p) => {
            let f = File::create(p)
                .map_err(|e| format!("failed to create output {}: {e}", p.display()))?;
            Ok(Some((BufWriter::with_capacity(256 * 1024, f), is_gzip_path(p))))
        }
    }
}

fn finalize_output(opt: &mut Option<(BufWriter<File>, bool)>, wrote_any: bool) -> Result<(), String> {
    if let Some((w, is_gz)) = opt {
        if *is_gz && !wrote_any {
            // Emit a valid empty gzip stream so empty .fq.gz outputs are valid gzip files
            let empty_gz = {
                let enc = GzEncoder::new(Vec::new(), Compression::fast());
                enc.finish().map_err(|e| format!("gzip finish error: {e}"))?
            };
            w.write_all(&empty_gz)
                .map_err(|e| format!("output write error: {e}"))?;
        }
        w.flush().map_err(|e| format!("output flush error: {e}"))?;
    }
    Ok(())
}

pub fn run_pipeline(cfg: &Config) -> Result<MergeStats, String> {
    let in1 = cfg
        .in1
        .as_deref()
        .ok_or_else(|| "missing input file".to_string())?;
    let mut reader = PairReader::open(in1, cfg.in2.as_deref())?;

    let mut out_w = open_output_writer(cfg.out.as_deref())?;
    let mut outu1_w = open_output_writer(cfg.outu1.as_deref())?;
    let mut outu2_w = open_output_writer(cfg.outu2.as_deref())?;

    let out_gz = out_w.as_ref().map(|(_, gz)| *gz).unwrap_or(false);
    let outu1_gz = outu1_w.as_ref().map(|(_, gz)| *gz).unwrap_or(false);
    let outu2_gz = outu2_w.as_ref().map(|(_, gz)| *gz).unwrap_or(false);

    let mut wrote_out = false;
    let mut wrote_u1 = false;
    let mut wrote_u2 = false;

    // Fast single-threaded path: zero thread spawn / synchronization overhead!
    if cfg.threads <= 1 {
        let mut batch = FastqBatch::default();
        let mut scratch = MergeScratch::default();
        let mut bout = BatchOutput::default();
        let mut total_stats = MergeStats::default();
        let mut remaining = cfg.reads_limit;
        let mut gz_out = out_gz.then(|| ReusableGzCompressor::new(cfg.ziplevel));
        let mut gz_u1 = outu1_gz.then(|| ReusableGzCompressor::new(cfg.ziplevel));
        let mut gz_u2 = outu2_gz.then(|| ReusableGzCompressor::new(cfg.ziplevel));
        let mut gz_buf = Vec::new();

        loop {
            let want = match remaining {
                Some(0) => break,
                Some(rem) => (rem as usize).min(DEFAULT_BATCH_RECORDS),
                None => DEFAULT_BATCH_RECORDS,
            };
            let n = reader.read_batch(want, &mut batch, false)?;
            if n == 0 {
                break;
            }
            if let Some(ref mut rem) = remaining {
                *rem = rem.saturating_sub(n as u64);
            }

            process_batch(&batch, cfg, &mut scratch, &mut bout);
            total_stats.merge_from(&bout.stats);

            if let Some((w, is_gz)) = out_w.as_mut() {
                if !bout.merged_buf.is_empty() {
                    if *is_gz {
                        gz_out.as_mut().unwrap().compress_into(&bout.merged_buf, &mut gz_buf)?;
                        w.write_all(&gz_buf).map_err(|e| format!("write error: {e}"))?;
                    } else {
                        w.write_all(&bout.merged_buf)
                            .map_err(|e| format!("write error: {e}"))?;
                    }
                    wrote_out = true;
                }
            }
            if let Some((w, is_gz)) = outu1_w.as_mut() {
                if !bout.unmerged1_buf.is_empty() {
                    if *is_gz {
                        gz_u1.as_mut().unwrap().compress_into(&bout.unmerged1_buf, &mut gz_buf)?;
                        w.write_all(&gz_buf).map_err(|e| format!("write error: {e}"))?;
                    } else {
                        w.write_all(&bout.unmerged1_buf)
                            .map_err(|e| format!("write error: {e}"))?;
                    }
                    wrote_u1 = true;
                }
            }
            if let Some((w, is_gz)) = outu2_w.as_mut() {
                if !bout.unmerged2_buf.is_empty() {
                    if *is_gz {
                        gz_u2.as_mut().unwrap().compress_into(&bout.unmerged2_buf, &mut gz_buf)?;
                        w.write_all(&gz_buf).map_err(|e| format!("write error: {e}"))?;
                    } else {
                        w.write_all(&bout.unmerged2_buf)
                            .map_err(|e| format!("write error: {e}"))?;
                    }
                    wrote_u2 = true;
                }
            }
        }

        finalize_output(&mut out_w, wrote_out)?;
        finalize_output(&mut outu1_w, wrote_u1)?;
        finalize_output(&mut outu2_w, wrote_u2)?;
        return Ok(total_stats);
    }

    // Multi-threaded pipeline with recycled batch & output buffers, reusable gzip compressors,
    // ordered chunk assembly, and unconditional abort/close on ANY error.
    let n_workers = cfg.threads;
    let in_cap = (n_workers + 4).max(4);
    let out_cap = (n_workers * 2).max(4);
    let in_q = Arc::new(BoundedQueue::<WorkItem>::new(in_cap));
    let out_q = Arc::new(BoundedQueue::<DoneItem>::new(out_cap));
    let recycle_q = Arc::new(BoundedQueue::<FastqBatch>::new(in_cap));
    let done_recycle_q = Arc::new(BoundedQueue::<DoneBuffers>::new(out_cap));

    let abort_flag = Arc::new(AtomicBool::new(false));
    let first_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

    let trigger_abort = {
        let abort_flag = Arc::clone(&abort_flag);
        let first_error = Arc::clone(&first_error);
        let in_q = Arc::clone(&in_q);
        let out_q = Arc::clone(&out_q);
        let recycle_q = Arc::clone(&recycle_q);
        let done_recycle_q = Arc::clone(&done_recycle_q);
        move |err: String| {
            let mut guard = first_error.lock().unwrap();
            if guard.is_none() {
                *guard = Some(err);
            }
            drop(guard);
            abort_flag.store(true, Ordering::Release);
            in_q.abort();
            out_q.abort();
            recycle_q.abort();
            done_recycle_q.abort();
        }
    };

    let cfg_arc = Arc::new(cfg.clone());
    let mut worker_handles = Vec::with_capacity(n_workers);

    for _ in 0..n_workers {
        let in_q = Arc::clone(&in_q);
        let out_q = Arc::clone(&out_q);
        let recycle_q = Arc::clone(&recycle_q);
        let done_recycle_q = Arc::clone(&done_recycle_q);
        let cfg_w = Arc::clone(&cfg_arc);
        let abort_flag = Arc::clone(&abort_flag);
        let first_error = Arc::clone(&first_error);

        let handle = thread::spawn(move || {
            let mut scratch = MergeScratch::default();
            let mut bout = BatchOutput::default();
            let mut gz_out = out_gz.then(|| ReusableGzCompressor::new(cfg_w.ziplevel));
            let mut gz_u1 = outu1_gz.then(|| ReusableGzCompressor::new(cfg_w.ziplevel));
            let mut gz_u2 = outu2_gz.then(|| ReusableGzCompressor::new(cfg_w.ziplevel));

            while !abort_flag.load(Ordering::Acquire) {
                let item = match in_q.pop() {
                    Some(it) => it,
                    None => break,
                };
                if abort_flag.load(Ordering::Acquire) {
                    break;
                }
                let seq_id = item.seq_id;
                let batch = item.batch;
                process_batch(&batch, &cfg_w, &mut scratch, &mut bout);
                recycle_q.try_push(batch);

                let mut bufs = done_recycle_q.try_pop().unwrap_or(DoneBuffers {
                    merged: Vec::new(),
                    unmerged1: Vec::new(),
                    unmerged2: Vec::new(),
                });

                let merged = if let Some(gz) = gz_out.as_mut() {
                    if let Err(e) = gz.compress_into(&bout.merged_buf, &mut bufs.merged) {
                        let mut g = first_error.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        drop(g);
                        abort_flag.store(true, Ordering::Release);
                        in_q.abort();
                        out_q.abort();
                        recycle_q.abort();
                        done_recycle_q.abort();
                        break;
                    }
                    bufs.merged
                } else {
                    std::mem::replace(&mut bout.merged_buf, bufs.merged)
                };

                let unmerged1 = if let Some(gz) = gz_u1.as_mut() {
                    if let Err(e) = gz.compress_into(&bout.unmerged1_buf, &mut bufs.unmerged1) {
                        let mut g = first_error.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        drop(g);
                        abort_flag.store(true, Ordering::Release);
                        in_q.abort();
                        out_q.abort();
                        recycle_q.abort();
                        done_recycle_q.abort();
                        break;
                    }
                    bufs.unmerged1
                } else {
                    std::mem::replace(&mut bout.unmerged1_buf, bufs.unmerged1)
                };

                let unmerged2 = if let Some(gz) = gz_u2.as_mut() {
                    if let Err(e) = gz.compress_into(&bout.unmerged2_buf, &mut bufs.unmerged2) {
                        let mut g = first_error.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        drop(g);
                        abort_flag.store(true, Ordering::Release);
                        in_q.abort();
                        out_q.abort();
                        recycle_q.abort();
                        done_recycle_q.abort();
                        break;
                    }
                    bufs.unmerged2
                } else {
                    std::mem::replace(&mut bout.unmerged2_buf, bufs.unmerged2)
                };

                let done = DoneItem {
                    seq_id,
                    merged,
                    unmerged1,
                    unmerged2,
                    stats: std::mem::take(&mut bout.stats),
                };
                if out_q.push(done).is_err() {
                    break;
                }
            }
        });
        worker_handles.push(handle);
    }

    // Spawn writer thread so reader and writer run concurrently without backpressure stall
    let writer_out_q = Arc::clone(&out_q);
    let writer_in_q = Arc::clone(&in_q);
    let writer_recycle_q = Arc::clone(&recycle_q);
    let writer_done_recycle_q = Arc::clone(&done_recycle_q);
    let writer_abort = Arc::clone(&abort_flag);
    let writer_err = Arc::clone(&first_error);
    let ordered = cfg.ordered;

    let writer_handle = thread::spawn(move || -> MergeStats {
        let mut total = MergeStats::default();
        let mut next_seq: u64 = 0;
        let mut pending: BTreeMap<u64, DoneItem> = BTreeMap::new();

        let mut flush_item = |it: DoneItem| -> Result<(), String> {
            total.merge_from(&it.stats);
            if let Some((w, _)) = out_w.as_mut() {
                if !it.merged.is_empty() {
                    w.write_all(&it.merged)
                        .map_err(|e| format!("write error: {e}"))?;
                    wrote_out = true;
                }
            }
            if let Some((w, _)) = outu1_w.as_mut() {
                if !it.unmerged1.is_empty() {
                    w.write_all(&it.unmerged1)
                        .map_err(|e| format!("write error: {e}"))?;
                    wrote_u1 = true;
                }
            }
            if let Some((w, _)) = outu2_w.as_mut() {
                if !it.unmerged2.is_empty() {
                    w.write_all(&it.unmerged2)
                        .map_err(|e| format!("write error: {e}"))?;
                    wrote_u2 = true;
                }
            }
            writer_done_recycle_q.try_push(DoneBuffers {
                merged: it.merged,
                unmerged1: it.unmerged1,
                unmerged2: it.unmerged2,
            });
            Ok(())
        };

        while !writer_abort.load(Ordering::Acquire) {
            let item = match writer_out_q.pop() {
                Some(it) => it,
                None => break,
            };
            if writer_abort.load(Ordering::Acquire) {
                break;
            }
            if ordered {
                if item.seq_id == next_seq {
                    if let Err(e) = flush_item(item) {
                        let mut g = writer_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        drop(g);
                        writer_abort.store(true, Ordering::Release);
                        writer_in_q.abort();
                        writer_out_q.abort();
                        writer_recycle_q.abort();
                        break;
                    }
                    next_seq += 1;
                    while let Some(next_it) = pending.remove(&next_seq) {
                        if let Err(e) = flush_item(next_it) {
                            let mut g = writer_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            drop(g);
                            writer_abort.store(true, Ordering::Release);
                            writer_in_q.abort();
                            writer_out_q.abort();
                            writer_recycle_q.abort();
                            break;
                        }
                        next_seq += 1;
                    }
                } else {
                    pending.insert(item.seq_id, item);
                }
            } else if let Err(e) = flush_item(item) {
                let mut g = writer_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(e);
                }
                drop(g);
                writer_abort.store(true, Ordering::Release);
                writer_in_q.abort();
                writer_out_q.abort();
                writer_recycle_q.abort();
                break;
            }
        }

        if !writer_abort.load(Ordering::Acquire) {
            for (_, it) in pending {
                if let Err(e) = flush_item(it) {
                    let mut g = writer_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                    drop(g);
                    writer_abort.store(true, Ordering::Release);
                    break;
                }
            }
            if !writer_abort.load(Ordering::Acquire) {
                if let Err(e) = finalize_output(&mut out_w, wrote_out)
                    .and_then(|_| finalize_output(&mut outu1_w, wrote_u1))
                    .and_then(|_| finalize_output(&mut outu2_w, wrote_u2))
                {
                    let mut g = writer_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                    drop(g);
                    writer_abort.store(true, Ordering::Release);
                }
            }
        }
        total
    });

    // Reader runs on current thread
    let mut seq_id: u64 = 0;
    let mut remaining = cfg.reads_limit;

    loop {
        if abort_flag.load(Ordering::Acquire) {
            break;
        }
        let want = match remaining {
            Some(0) => break,
            Some(rem) => (rem as usize).min(DEFAULT_BATCH_RECORDS),
            None => DEFAULT_BATCH_RECORDS,
        };
        let mut batch = recycle_q.try_pop().unwrap_or_default();
        match reader.read_batch(want, &mut batch, true) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(ref mut rem) = remaining {
                    *rem = rem.saturating_sub(n as u64);
                }
                if in_q.push(WorkItem { seq_id, batch }).is_err() {
                    break;
                }
                seq_id += 1;
            }
            Err(e) => {
                trigger_abort(e);
                break;
            }
        }
    }

    // Close input queue so all workers drain and terminate cleanly
    in_q.close();
    for h in worker_handles {
        let _ = h.join();
    }
    // Close output queue after all workers finish so writer drains and terminates cleanly
    out_q.close();
    let total_stats = writer_handle.join().unwrap_or_default();

    if let Some(err) = first_error.lock().unwrap().take() {
        return Err(err);
    }
    Ok(total_stats)
}
