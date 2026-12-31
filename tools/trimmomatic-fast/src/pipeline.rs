use crate::cli::{Config, Mode};
use crate::fastq::{
    compress_gzip_member, FastqReader, GzipMemberEncoder, OutputSink, RecordChunk, RecordSpan,
};
use crate::trimmers::{apply_pipeline_pe, apply_pipeline_se, ReadView, Trimmer, WorkerScratch};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

const CHUNK_RECORDS_SE: usize = 2048;
const CHUNK_RECORDS_PE: usize = 1024;

#[derive(Clone, Copy, Default, Debug)]
pub struct TrimStats {
    pub input: u64,
    pub surviving_both: u64,
    pub surviving_fwd: u64,
    pub surviving_rev: u64,
}

impl TrimStats {
    pub fn merge(&mut self, other: &TrimStats) {
        self.input += other.input;
        self.surviving_both += other.surviving_both;
        self.surviving_fwd += other.surviving_fwd;
        self.surviving_rev += other.surviving_rev;
    }

    pub fn format_se(&self) -> String {
        let dropped = self.input.saturating_sub(self.surviving_fwd);
        let pct_surv = if self.input > 0 {
            100.0 * (self.surviving_fwd as f64) / (self.input as f64)
        } else {
            0.0
        };
        let pct_drop = if self.input > 0 {
            100.0 * (dropped as f64) / (self.input as f64)
        } else {
            0.0
        };
        format!(
            "Input Reads: {} Surviving: {} ({:.2}%) Dropped: {} ({:.2}%)",
            self.input, self.surviving_fwd, pct_surv, dropped, pct_drop
        )
    }

    pub fn format_pe(&self) -> String {
        let dropped = self
            .input
            .saturating_sub(self.surviving_both + self.surviving_fwd + self.surviving_rev);
        let denom = self.input as f64;
        let pct = |x: u64| if self.input > 0 { 100.0 * (x as f64) / denom } else { 0.0 };
        format!(
            "Input Read Pairs: {} Both Surviving: {} ({:.2}%) Forward Only Surviving: {} ({:.2}%) Reverse Only Surviving: {} ({:.2}%) Dropped: {} ({:.2}%)",
            self.input,
            self.surviving_both,
            pct(self.surviving_both),
            self.surviving_fwd,
            pct(self.surviving_fwd),
            self.surviving_rev,
            pct(self.surviving_rev),
            dropped,
            pct(dropped)
        )
    }
}

#[inline]
fn write_fastq_record(
    dst: &mut Vec<u8>,
    name: &[u8],
    seq: &[u8],
    comment: &[u8],
    qual: &[u8],
) {
    dst.reserve(name.len() + seq.len() + comment.len() + qual.len() + 6);
    dst.push(b'@');
    dst.extend_from_slice(name);
    dst.push(b'\n');
    dst.extend_from_slice(seq);
    dst.extend_from_slice(b"\n+");
    dst.extend_from_slice(comment);
    dst.push(b'\n');
    dst.extend_from_slice(qual);
    dst.push(b'\n');
}

#[cfg(not(feature = "blood-backport"))]
#[inline]
fn push_usize_ascii(dst: &mut Vec<u8>, mut v: usize) {
    let mut tmp = [0u8; 24];
    let mut n = 0usize;
    if v == 0 {
        dst.push(b'0');
        return;
    }
    while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    for i in (0..n).rev() {
        dst.push(tmp[i]);
    }
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline]
fn push_usize_ascii(dst: &mut Vec<u8>, v: usize) {
    packed_decimal::push_u64(dst, v as u64);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, usize::MAX] {
        bytes.truncate(1);
        push_usize_ascii(&mut bytes, n);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}

#[inline]
fn write_trimlog_entry(dst: &mut Vec<u8>, name: &[u8], orig_len: usize, view: &ReadView) {
    dst.extend_from_slice(name);
    if view.alive {
        let len = view.len();
        let start = view.head_pos;
        let end = start + len;
        let trim_tail = orig_len.saturating_sub(end);
        dst.push(b' ');
        push_usize_ascii(dst, len);
        dst.push(b' ');
        push_usize_ascii(dst, start);
        dst.push(b' ');
        push_usize_ascii(dst, end);
        dst.push(b' ');
        push_usize_ascii(dst, trim_tail);
        dst.push(b'\n');
    } else {
        dst.extend_from_slice(b" 0 0 0 0\n");
    }
}

struct BoundedQueue<T> {
    inner: Mutex<QueueState<T>>,
    not_empty: Condvar,
    not_full: Condvar,
    cap: usize,
}

struct QueueState<T> {
    buf: VecDeque<T>,
    closed: bool,
}

impl<T> BoundedQueue<T> {
    fn new(cap: usize) -> Self {
        Self {
            inner: Mutex::new(QueueState {
                buf: VecDeque::with_capacity(cap),
                closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            cap: cap.max(1),
        }
    }

    fn push(&self, item: T) -> bool {
        let mut g = self.inner.lock().unwrap();
        while g.buf.len() >= self.cap && !g.closed {
            g = self.not_full.wait(g).unwrap();
        }
        if g.closed {
            return false;
        }
        g.buf.push_back(item);
        self.not_empty.notify_one();
        true
    }

    fn pop(&self) -> Option<T> {
        let mut g = self.inner.lock().unwrap();
        loop {
            if let Some(v) = g.buf.pop_front() {
                self.not_full.notify_one();
                return Some(v);
            }
            if g.closed {
                return None;
            }
            g = self.not_empty.wait(g).unwrap();
        }
    }

    fn close(&self) {
        let mut g = self.inner.lock().unwrap();
        g.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

struct OrderedSink<T> {
    inner: Mutex<OrderedState<T>>,
    cv: Condvar,
    max_pending: usize,
}

struct OrderedState<T> {
    next_id: usize,
    pending: BTreeMap<usize, T>,
    closed: bool,
}

impl<T> OrderedSink<T> {
    fn new(max_pending: usize) -> Self {
        Self {
            inner: Mutex::new(OrderedState {
                next_id: 0,
                pending: BTreeMap::new(),
                closed: false,
            }),
            cv: Condvar::new(),
            max_pending: max_pending.max(4),
        }
    }

    fn push(&self, id: usize, item: T) {
        let mut g = self.inner.lock().unwrap();
        while g.pending.len() >= self.max_pending && id != g.next_id && !g.closed {
            g = self.cv.wait(g).unwrap();
        }
        if g.closed {
            return;
        }
        g.pending.insert(id, item);
        self.cv.notify_all();
    }

    fn pop_next(&self) -> Option<T> {
        let mut g = self.inner.lock().unwrap();
        loop {
            let next_id = g.next_id;
            if let Some(v) = g.pending.remove(&next_id) {
                g.next_id += 1;
                self.cv.notify_all();
                return Some(v);
            }
            if g.closed {
                return None;
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    fn close(&self) {
        let mut g = self.inner.lock().unwrap();
        g.closed = true;
        self.cv.notify_all();
    }
}

pub fn run(cfg: &Config) -> io::Result<()> {
    match &cfg.mode {
        Mode::Se { input, output } => run_se(cfg, input, output),
        Mode::Pe {
            in1,
            in2,
            out1p,
            out1u,
            out2p,
            out2u,
        } => run_pe(cfg, in1, in2, out1p, out1u, out2p, out2u),
    }
}

struct TrimCtx<'a> {
    trimmers: &'a [Trimmer],
    phred_offset: i32,
    want_trimlog: bool,
}

struct PeOutBufs<'a> {
    out1p: &'a mut Vec<u8>,
    out1u: &'a mut Vec<u8>,
    out2p: &'a mut Vec<u8>,
    out2u: &'a mut Vec<u8>,
    log_buf: &'a mut Vec<u8>,
}

fn process_se_records(
    data: &[u8],
    recs: &[RecordSpan],
    ctx: &TrimCtx<'_>,
    scratch: &mut WorkerScratch,
    out_buf: &mut Vec<u8>,
    log_buf: &mut Vec<u8>,
) -> TrimStats {
    let mut stats = TrimStats::default();
    for r in recs {
        let name = &data[r.name_start as usize..r.name_end as usize];
        let seq = &data[r.seq_start as usize..r.seq_end as usize];
        let comment = &data[r.comment_start as usize..r.comment_end as usize];
        let qual = &data[r.qual_start as usize..r.qual_end as usize];

        stats.input += 1;
        let view = apply_pipeline_se(ctx.trimmers, seq, qual, ctx.phred_offset, scratch);
        if view.alive {
            stats.surviving_fwd += 1;
            let s_out = view.slice(seq);
            let q_out = view.qual_slice(qual, &scratch.qual_buf1);
            write_fastq_record(out_buf, name, s_out, comment, q_out);
        }
        if ctx.want_trimlog {
            write_trimlog_entry(log_buf, name, seq.len(), &view);
        }
    }
    stats
}

struct SeProcessed {
    out: Vec<u8>,
    log: Vec<u8>,
    stats: TrimStats,
}

fn run_se(cfg: &Config, input_path: &str, output_path: &str) -> io::Result<()> {
    let mut reader = FastqReader::open(input_path)?;
    let phred_offset = if cfg.phred_offset == 0 {
        let det = reader.detect_phred_offset()?;
        if det == 0 {
            eprintln!("Error: Unable to detect quality encoding");
            std::process::exit(1);
        }
        eprintln!("Quality encoding detected as phred{}", det);
        det
    } else {
        cfg.phred_offset
    };

    let mut sink = OutputSink::open(output_path)?;
    let mut trimlog_writer = cfg
        .trimlog
        .as_deref()
        .map(|p| File::create(p).map(|f| BufWriter::with_capacity(256 * 1024, f)))
        .transpose()?;
    let want_log = trimlog_writer.is_some();

    let mut total_stats = TrimStats::default();

    let ctx = TrimCtx {
        trimmers: &cfg.trimmers,
        phred_offset,
        want_trimlog: want_log,
    };

    if cfg.threads <= 1 {
        let mut scratch = WorkerScratch::new();
        let mut recs = Vec::with_capacity(CHUNK_RECORDS_SE);
        let mut out_buf = Vec::with_capacity(512 * 1024);
        let mut log_buf = Vec::with_capacity(if want_log { 128 * 1024 } else { 0 });
        let mut gz_enc = if sink.is_gzip {
            Some(GzipMemberEncoder::new())
        } else {
            None
        };
        let mut gz_buf = Vec::new();

        while reader.next_chunk_inplace(CHUNK_RECORDS_SE, &mut recs, |data, spans| {
            out_buf.clear();
            log_buf.clear();
            let st = process_se_records(
                data,
                spans,
                &ctx,
                &mut scratch,
                &mut out_buf,
                &mut log_buf,
            );
            total_stats.merge(&st);
            if !out_buf.is_empty() {
                if let Some(ref mut enc) = gz_enc {
                    enc.encode_into(&out_buf, &mut gz_buf)?;
                    sink.write_prepared(&gz_buf)?;
                } else {
                    sink.write_prepared(&out_buf)?;
                }
            }
            if let Some(ref mut lw) = trimlog_writer {
                if !log_buf.is_empty() {
                    lw.write_all(&log_buf)?;
                }
            }
            Ok(())
        })? {}
    } else {
        let n_workers = cfg.threads;
        let is_gzip = sink.is_gzip;
        let trimmers = Arc::new(cfg.trimmers.clone());
        let in_q = Arc::new(BoundedQueue::<(usize, RecordChunk)>::new(n_workers * 2));
        let out_q = Arc::new(OrderedSink::<io::Result<SeProcessed>>::new(n_workers * 2));

        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let iq = Arc::clone(&in_q);
            let oq = Arc::clone(&out_q);
            let tr = Arc::clone(&trimmers);
            workers.push(thread::spawn(move || {
                let mut scratch = WorkerScratch::new();
                let mut gz_enc = if is_gzip {
                    Some(GzipMemberEncoder::new())
                } else {
                    None
                };
                let mut raw_reuse = Vec::new();
                let wctx = TrimCtx {
                    trimmers: &tr,
                    phred_offset,
                    want_trimlog: want_log,
                };
                while let Some((id, chunk)) = iq.pop() {
                    let mut log_buf = Vec::with_capacity(if want_log {
                        chunk.records.len() * 48
                    } else {
                        0
                    });
                    let res = if let Some(ref mut enc) = gz_enc {
                        raw_reuse.clear();
                        let stats = process_se_records(
                            &chunk.data,
                            &chunk.records,
                            &wctx,
                            &mut scratch,
                            &mut raw_reuse,
                            &mut log_buf,
                        );
                        if raw_reuse.is_empty() {
                            Ok(SeProcessed {
                                out: Vec::new(),
                                log: log_buf,
                                stats,
                            })
                        } else {
                            enc.encode_vec(&raw_reuse).map(|gz| SeProcessed {
                                out: gz,
                                log: log_buf,
                                stats,
                            })
                        }
                    } else {
                        let mut out_buf = Vec::with_capacity(chunk.data.len());
                        let stats = process_se_records(
                            &chunk.data,
                            &chunk.records,
                            &wctx,
                            &mut scratch,
                            &mut out_buf,
                            &mut log_buf,
                        );
                        Ok(SeProcessed {
                            out: out_buf,
                            log: log_buf,
                            stats,
                        })
                    };
                    oq.push(id, res);
                }
            }));
        }

        let iq_prod = Arc::clone(&in_q);
        let prod_handle = thread::spawn(move || -> io::Result<()> {
            let res = (|| -> io::Result<()> {
                let mut id = 0usize;
                while let Some(chunk) = reader.next_chunk(CHUNK_RECORDS_SE)? {
                    if !iq_prod.push((id, chunk)) {
                        break;
                    }
                    id += 1;
                }
                Ok(())
            })();
            iq_prod.close();
            res
        });

        let iq_join = Arc::clone(&in_q);
        let oq_close = Arc::clone(&out_q);
        let join_handle = thread::spawn(move || -> io::Result<()> {
            let prod_res = match prod_handle.join() {
                Ok(r) => r,
                Err(_) => Err(io::Error::other("reader thread panicked")),
            };
            iq_join.close();
            for w in workers {
                let _ = w.join();
            }
            oq_close.close();
            prod_res
        });

        let mut first_err: Option<io::Error> = None;
        while let Some(res) = out_q.pop_next() {
            match res {
                Ok(proc) => {
                    total_stats.merge(&proc.stats);
                    if let Err(e) = sink.write_prepared(&proc.out) {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        in_q.close();
                        out_q.close();
                        break;
                    }
                    if let Some(ref mut lw) = trimlog_writer {
                        if !proc.log.is_empty() {
                            if let Err(e) = lw.write_all(&proc.log) {
                                if first_err.is_none() {
                                    first_err = Some(e);
                                }
                                in_q.close();
                                out_q.close();
                                break;
                            }
                        }
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    in_q.close();
                    out_q.close();
                    break;
                }
            }
        }

        let join_res = match join_handle.join() {
            Ok(r) => r,
            Err(_) => Err(io::Error::other("pipeline coordinator panicked")),
        };
        if let Some(e) = first_err {
            return Err(e);
        }
        join_res?;
    }

    sink.finish()?;
    if let Some(ref mut lw) = trimlog_writer {
        lw.flush()?;
    }

    eprintln!("{}", total_stats.format_se());
    eprintln!("TrimmomaticSE: Completed successfully");
    Ok(())
}

struct PeProcessed {
    out1p: Vec<u8>,
    out1u: Vec<u8>,
    out2p: Vec<u8>,
    out2u: Vec<u8>,
    log: Vec<u8>,
    stats: TrimStats,
}

fn process_pe_records(
    d1: &[u8],
    r1s: &[RecordSpan],
    d2: &[u8],
    r2s: &[RecordSpan],
    ctx: &TrimCtx<'_>,
    scratch: &mut WorkerScratch,
    out: &mut PeOutBufs<'_>,
) -> TrimStats {
    let mut stats = TrimStats::default();
    let n = r1s.len().min(r2s.len());
    for i in 0..n {
        let r1 = &r1s[i];
        let r2 = &r2s[i];

        let name1 = &d1[r1.name_start as usize..r1.name_end as usize];
        let seq1 = &d1[r1.seq_start as usize..r1.seq_end as usize];
        let comment1 = &d1[r1.comment_start as usize..r1.comment_end as usize];
        let qual1 = &d1[r1.qual_start as usize..r1.qual_end as usize];

        let name2 = &d2[r2.name_start as usize..r2.name_end as usize];
        let seq2 = &d2[r2.seq_start as usize..r2.seq_end as usize];
        let comment2 = &d2[r2.comment_start as usize..r2.comment_end as usize];
        let qual2 = &d2[r2.qual_start as usize..r2.qual_end as usize];

        stats.input += 1;
        let (v1, v2) = apply_pipeline_pe(
            ctx.trimmers,
            seq1,
            qual1,
            seq2,
            qual2,
            ctx.phred_offset,
            scratch,
        );

        match (v1.alive, v2.alive) {
            (true, true) => {
                stats.surviving_both += 1;
                let s1 = v1.slice(seq1);
                let q1 = v1.qual_slice(qual1, &scratch.qual_buf1);
                let s2 = v2.slice(seq2);
                let q2 = v2.qual_slice(qual2, &scratch.qual_buf2);
                write_fastq_record(out.out1p, name1, s1, comment1, q1);
                write_fastq_record(out.out2p, name2, s2, comment2, q2);
            }
            (true, false) => {
                stats.surviving_fwd += 1;
                let s1 = v1.slice(seq1);
                let q1 = v1.qual_slice(qual1, &scratch.qual_buf1);
                write_fastq_record(out.out1u, name1, s1, comment1, q1);
            }
            (false, true) => {
                stats.surviving_rev += 1;
                let s2 = v2.slice(seq2);
                let q2 = v2.qual_slice(qual2, &scratch.qual_buf2);
                write_fastq_record(out.out2u, name2, s2, comment2, q2);
            }
            (false, false) => {}
        }

        if ctx.want_trimlog {
            write_trimlog_entry(out.log_buf, name1, seq1.len(), &v1);
            write_trimlog_entry(out.log_buf, name2, seq2.len(), &v2);
        }
    }
    stats
}

#[allow(clippy::too_many_arguments)]
fn run_pe(
    cfg: &Config,
    in1_path: &str,
    in2_path: &str,
    out1p_path: &str,
    out1u_path: &str,
    out2p_path: &str,
    out2u_path: &str,
) -> io::Result<()> {
    let mut reader1 = FastqReader::open(in1_path)?;
    let mut reader2 = FastqReader::open(in2_path)?;

    let phred_offset = if cfg.phred_offset == 0 {
        let p1 = reader1.detect_phred_offset()?;
        let p2 = reader2.detect_phred_offset()?;
        if p1 != p2 || p1 == 0 {
            eprintln!("Error: Unable to detect quality encoding");
            std::process::exit(1);
        }
        eprintln!("Quality encoding detected as phred{}", p1);
        p1
    } else {
        cfg.phred_offset
    };

    let mut sink1p = OutputSink::open(out1p_path)?;
    let mut sink1u = OutputSink::open(out1u_path)?;
    let mut sink2p = OutputSink::open(out2p_path)?;
    let mut sink2u = OutputSink::open(out2u_path)?;
    let mut trimlog_writer = cfg
        .trimlog
        .as_deref()
        .map(|p| File::create(p).map(|f| BufWriter::with_capacity(256 * 1024, f)))
        .transpose()?;
    let want_log = trimlog_writer.is_some();

    let mut total_stats = TrimStats::default();

    let ctx = TrimCtx {
        trimmers: &cfg.trimmers,
        phred_offset,
        want_trimlog: want_log,
    };

    if cfg.threads <= 1 {
        let mut scratch = WorkerScratch::new();
        let mut r1s = Vec::with_capacity(CHUNK_RECORDS_PE);
        let mut r2s = Vec::with_capacity(CHUNK_RECORDS_PE);
        let mut out1p = Vec::with_capacity(512 * 1024);
        let mut out1u = Vec::with_capacity(64 * 1024);
        let mut out2p = Vec::with_capacity(512 * 1024);
        let mut out2u = Vec::with_capacity(64 * 1024);
        let mut log_buf = Vec::with_capacity(if want_log { 128 * 1024 } else { 0 });
        let any_gz = sink1p.is_gzip || sink1u.is_gzip || sink2p.is_gzip || sink2u.is_gzip;
        let mut gz_enc = if any_gz {
            Some(GzipMemberEncoder::new())
        } else {
            None
        };
        let mut gz_buf = Vec::new();

        while let (Some(len1), Some(len2)) = (
            reader1.prepare_chunk_inplace(CHUNK_RECORDS_PE, &mut r1s)?,
            reader2.prepare_chunk_inplace(CHUNK_RECORDS_PE, &mut r2s)?,
        ) {
            out1p.clear();
            out1u.clear();
            out2p.clear();
            out2u.clear();
            log_buf.clear();

            let mut bufs = PeOutBufs {
                out1p: &mut out1p,
                out1u: &mut out1u,
                out2p: &mut out2p,
                out2u: &mut out2u,
                log_buf: &mut log_buf,
            };
            let st = process_pe_records(
                reader1.current_slice(len1),
                &r1s,
                reader2.current_slice(len2),
                &r2s,
                &ctx,
                &mut scratch,
                &mut bufs,
            );
            reader1.consume(len1);
            reader2.consume(len2);
            total_stats.merge(&st);

            write_maybe_gz(&mut sink1p, &out1p, &mut gz_enc, &mut gz_buf)?;
            write_maybe_gz(&mut sink1u, &out1u, &mut gz_enc, &mut gz_buf)?;
            write_maybe_gz(&mut sink2p, &out2p, &mut gz_enc, &mut gz_buf)?;
            write_maybe_gz(&mut sink2u, &out2u, &mut gz_enc, &mut gz_buf)?;
            if let Some(ref mut lw) = trimlog_writer {
                if !log_buf.is_empty() {
                    lw.write_all(&log_buf)?;
                }
            }
        }
    } else {
        let n_workers = cfg.threads;
        let gz1p = sink1p.is_gzip;
        let gz1u = sink1u.is_gzip;
        let gz2p = sink2p.is_gzip;
        let gz2u = sink2u.is_gzip;
        let any_gz = gz1p || gz1u || gz2p || gz2u;

        let trimmers = Arc::new(cfg.trimmers.clone());
        let r1_q = Arc::new(BoundedQueue::<io::Result<RecordChunk>>::new(
            (n_workers * 2).min(12),
        ));
        let r2_q = Arc::new(BoundedQueue::<io::Result<RecordChunk>>::new(
            (n_workers * 2).min(12),
        ));
        let work_q = Arc::new(BoundedQueue::<(usize, RecordChunk, RecordChunk)>::new(
            n_workers.max(2),
        ));
        let out_q = Arc::new(OrderedSink::<io::Result<PeProcessed>>::new(n_workers * 2));

        let r1_q_prod = Arc::clone(&r1_q);
        let h_r1 = thread::spawn(move || {
            loop {
                match reader1.next_chunk(CHUNK_RECORDS_PE) {
                    Ok(Some(c)) => {
                        if !r1_q_prod.push(Ok(c)) {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let _ = r1_q_prod.push(Err(e));
                        break;
                    }
                }
            }
            r1_q_prod.close();
        });

        let r2_q_prod = Arc::clone(&r2_q);
        let h_r2 = thread::spawn(move || {
            loop {
                match reader2.next_chunk(CHUNK_RECORDS_PE) {
                    Ok(Some(c)) => {
                        if !r2_q_prod.push(Ok(c)) {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let _ = r2_q_prod.push(Err(e));
                        break;
                    }
                }
            }
            r2_q_prod.close();
        });

        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let wq = Arc::clone(&work_q);
            let oq = Arc::clone(&out_q);
            let tr = Arc::clone(&trimmers);
            workers.push(thread::spawn(move || {
                let mut scratch = WorkerScratch::new();
                let mut gz_enc = if any_gz {
                    Some(GzipMemberEncoder::new())
                } else {
                    None
                };
                let mut raw1p = Vec::new();
                let mut raw1u = Vec::new();
                let mut raw2p = Vec::new();
                let mut raw2u = Vec::new();
                let wctx = TrimCtx {
                    trimmers: &tr,
                    phred_offset,
                    want_trimlog: want_log,
                };
                while let Some((id, c1, c2)) = wq.pop() {
                    let mut log_buf = Vec::with_capacity(if want_log {
                        c1.records.len() * 96
                    } else {
                        0
                    });

                    let prep = if let Some(ref mut enc) = gz_enc {
                        raw1p.clear();
                        raw1u.clear();
                        raw2p.clear();
                        raw2u.clear();
                        let mut bufs = PeOutBufs {
                            out1p: &mut raw1p,
                            out1u: &mut raw1u,
                            out2p: &mut raw2p,
                            out2u: &mut raw2u,
                            log_buf: &mut log_buf,
                        };
                        let stats = process_pe_records(
                            &c1.data,
                            &c1.records,
                            &c2.data,
                            &c2.records,
                            &wctx,
                            &mut scratch,
                            &mut bufs,
                        );
                        (|| -> io::Result<PeProcessed> {
                            let out1p = maybe_compress_reuse(&raw1p, gz1p, enc)?;
                            let out1u = maybe_compress_reuse(&raw1u, gz1u, enc)?;
                            let out2p = maybe_compress_reuse(&raw2p, gz2p, enc)?;
                            let out2u = maybe_compress_reuse(&raw2u, gz2u, enc)?;
                            Ok(PeProcessed {
                                out1p,
                                out1u,
                                out2p,
                                out2u,
                                log: log_buf,
                                stats,
                            })
                        })()
                    } else {
                        let mut out1p = Vec::with_capacity(c1.data.len());
                        let mut out1u = Vec::with_capacity(c1.data.len() / 8);
                        let mut out2p = Vec::with_capacity(c2.data.len());
                        let mut out2u = Vec::with_capacity(c2.data.len() / 8);
                        let mut bufs = PeOutBufs {
                            out1p: &mut out1p,
                            out1u: &mut out1u,
                            out2p: &mut out2p,
                            out2u: &mut out2u,
                            log_buf: &mut log_buf,
                        };
                        let stats = process_pe_records(
                            &c1.data,
                            &c1.records,
                            &c2.data,
                            &c2.records,
                            &wctx,
                            &mut scratch,
                            &mut bufs,
                        );
                        Ok(PeProcessed {
                            out1p,
                            out1u,
                            out2p,
                            out2u,
                            log: log_buf,
                            stats,
                        })
                    };
                    oq.push(id, prep);
                }
            }));
        }

        let r1_q_pair = Arc::clone(&r1_q);
        let r2_q_pair = Arc::clone(&r2_q);
        let wq_pair = Arc::clone(&work_q);
        let pair_handle = thread::spawn(move || -> io::Result<()> {
            let res = (|| -> io::Result<()> {
                let mut id = 0usize;
                loop {
                    match (r1_q_pair.pop(), r2_q_pair.pop()) {
                        (Some(c1_res), Some(c2_res)) => {
                            let c1 = c1_res?;
                            let c2 = c2_res?;
                            if !wq_pair.push((id, c1, c2)) {
                                break;
                            }
                            id += 1;
                        }
                        (Some(Err(e)), None) | (None, Some(Err(e))) => return Err(e),
                        (None, None) | (Some(Ok(_)), None) | (None, Some(Ok(_))) => break,
                    }
                }
                Ok(())
            })();
            r1_q_pair.close();
            r2_q_pair.close();
            wq_pair.close();
            let _ = h_r1.join();
            let _ = h_r2.join();
            res
        });

        let wq_join = Arc::clone(&work_q);
        let oq_close = Arc::clone(&out_q);
        let join_handle = thread::spawn(move || -> io::Result<()> {
            let pair_res = match pair_handle.join() {
                Ok(r) => r,
                Err(_) => Err(io::Error::other("pair coordinator panicked")),
            };
            wq_join.close();
            for w in workers {
                let _ = w.join();
            }
            oq_close.close();
            pair_res
        });

        let mut first_err: Option<io::Error> = None;
        while let Some(res) = out_q.pop_next() {
            match res {
                Ok(proc) => {
                    total_stats.merge(&proc.stats);
                    for (sink, buf) in [
                        (&mut sink1p, &proc.out1p),
                        (&mut sink1u, &proc.out1u),
                        (&mut sink2p, &proc.out2p),
                        (&mut sink2u, &proc.out2u),
                    ] {
                        if let Err(e) = sink.write_prepared(buf) {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                            break;
                        }
                    }
                    if first_err.is_none() {
                        if let Some(ref mut lw) = trimlog_writer {
                            if !proc.log.is_empty() {
                                if let Err(e) = lw.write_all(&proc.log) {
                                    first_err = Some(e);
                                }
                            }
                        }
                    }
                    if first_err.is_some() {
                        r1_q.close();
                        r2_q.close();
                        work_q.close();
                        out_q.close();
                        break;
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    r1_q.close();
                    r2_q.close();
                    work_q.close();
                    out_q.close();
                    break;
                }
            }
        }

        let join_res = match join_handle.join() {
            Ok(r) => r,
            Err(_) => Err(io::Error::other("pipeline coordinator panicked")),
        };
        if let Some(e) = first_err {
            return Err(e);
        }
        join_res?;
    }

    sink1p.finish()?;
    sink1u.finish()?;
    sink2p.finish()?;
    sink2u.finish()?;
    if let Some(ref mut lw) = trimlog_writer {
        lw.flush()?;
    }

    eprintln!("{}", total_stats.format_pe());
    eprintln!("TrimmomaticPE: Completed successfully");
    Ok(())
}

#[inline]
fn write_maybe_gz(
    sink: &mut OutputSink,
    buf: &[u8],
    gz_enc: &mut Option<GzipMemberEncoder>,
    gz_buf: &mut Vec<u8>,
) -> io::Result<()> {
    if buf.is_empty() {
        return Ok(());
    }
    if sink.is_gzip {
        if let Some(ref mut enc) = gz_enc {
            enc.encode_into(buf, gz_buf)?;
            sink.write_prepared(gz_buf)
        } else {
            let gz = compress_gzip_member(buf)?;
            sink.write_prepared(&gz)
        }
    } else {
        sink.write_prepared(buf)
    }
}

#[inline]
fn maybe_compress_reuse(
    buf: &[u8],
    is_gz: bool,
    enc: &mut GzipMemberEncoder,
) -> io::Result<Vec<u8>> {
    if buf.is_empty() {
        return Ok(Vec::new());
    }
    if is_gz {
        enc.encode_vec(buf)
    } else {
        Ok(buf.to_vec())
    }
}
